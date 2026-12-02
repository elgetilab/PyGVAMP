#!/usr/bin/env python
"""Re-run the analysis of finished experiments with the current code.

Reason (2026-12-01): ITS/CK/transition matrices from older code were computed
on a non-contiguous 50k-frame subsample, so their absolute timescales are not
time-calibrated. The current analysis takes kinetics from a probabilities-only
pass over every frame (``kinetics_probs.npz``) and guards the Koopman
eigenvalues. See NEXT_STEPS.md item 1.

Why not ``pygvamp --only_analysis --resume``: it rebuilds graphs from the CLI
rather than the run's ``config.yaml``, needs ``--epochs`` to match the trained
budget, skips analyses that already have ``analysis_complete.json``, and finds
no model in runs that predate ``training_complete.json``. This driver instead
takes every setting from the run's own ``config.yaml`` and analyses exactly the
models whose analysis directories exist.

Non-destructive: results go to ``<exp_dir>/<out_subdir>/<exp_name>/`` (default
``analysis_fullframe``); the original ``analysis/`` is not touched. A finished
analysis writes ``rerun_complete.json`` and is skipped next time.

Usage:
    python cluster_scripts/rerun_analysis_fullframe.py EXP_DIR [EXP_DIR ...]
    python cluster_scripts/rerun_analysis_fullframe.py --dry_run EXP_DIR
"""
import argparse
import json
import re
import sys
import time
import traceback
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import yaml

MARKER = 'rerun_complete.json'


def load_config(exp_dir: Path) -> SimpleNamespace:
    """BaseConfig defaults overlaid with the run's config.yaml.

    A namespace rather than BaseConfig(**yaml): older configs carry keys that
    no longer exist and preset subclasses add their own, so the constructor
    would reject them.
    """
    from pygv.config.base_config import BaseConfig
    base = {f.name: getattr(BaseConfig(), f.name) for f in fields(BaseConfig)}
    with open(exp_dir / 'config.yaml') as f:
        saved = yaml.safe_load(f) or {}
    base.update(saved)
    # --cache is a CLI flag, not saved in config.yaml: use the run's cache
    # dir if it has one.
    base.setdefault('cache', (exp_dir / 'cache').is_dir())
    # Read by _create_analysis_args when the lag is not in the model path; the
    # lag from the analysis name overrides it below anyway.
    base.setdefault('lag_times', [base.get('lag_time')])
    return SimpleNamespace(**base)


def newest_model(training_dir: Path):
    models = sorted(training_dir.glob('*/models/best_model.pt'))
    if models:
        return models[-1]
    flat = training_dir / 'best_model.pt'
    return flat if flat.exists() else None


def lag_from_name(exp_name: str):
    m = re.match(r'lag(\d+(?:\.\d+)?)ns', exp_name)
    return float(m.group(1)) if m else None


def plan(exp_dir: Path):
    """(exp_name, model_path) for every analysis dir that has a model."""
    jobs, missing = [], []
    adir = exp_dir / 'analysis'
    if not adir.is_dir():
        return jobs, missing
    for a in sorted(p for p in adir.iterdir() if p.is_dir()):
        model = newest_model(exp_dir / 'training' / a.name)
        (jobs if model else missing).append((a.name, model))
    return jobs, missing


def remap(path, path_map):
    """Apply the first matching OLD=NEW prefix replacement."""
    if not isinstance(path, str):
        return path
    for old, new in path_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def unmap(path, path_map):
    for old, new in path_map:
        if path.startswith(new):
            return old + path[len(new):]
    return path


def link_caches(args, path_map):
    """Make a cache built on the original machine findable after a move.

    The dataset cache name hashes the absolute trajectory paths, so moved data
    misses the cache and would rebuild every graph (hours for NTL9). The cache
    content does not depend on the paths, so link the old-hash file under the
    hash the moved paths produce.
    """
    import hashlib
    from pygv.pipe.analysis import find_trajectory_files
    if not path_map or not args.cache_dir or not Path(args.cache_dir).is_dir():
        return
    files = find_trajectory_files(dataset_path=args.traj_dir, file_pattern=args.file_pattern)

    def h(fs):
        return hashlib.md5(str(sorted(fs)).encode()).hexdigest()[:8]

    old_h, new_h = h([unmap(f, path_map) for f in files]), h(files)
    if old_h == new_h:
        return
    for pkl in Path(args.cache_dir).glob(f'vampnet_data_{old_h}_*.pkl'):
        target = pkl.with_name(pkl.name.replace(old_h, new_h, 1))
        if not target.exists():
            target.symlink_to(pkl.resolve())
            print(f"Linked cache {pkl.name} -> {target.name} (moved trajectory paths)")


def run_one(exp_dir: Path, exp_name: str, model_path: Path, out_subdir: str,
            path_map=()) -> dict:
    from pygv.pipe.master_pipeline import PipelineOrchestrator
    from pygv.pipe.analysis import run_analysis

    cfg = load_config(exp_dir)
    for key in ('traj_dir', 'top'):
        setattr(cfg, key, remap(getattr(cfg, key), path_map))
    pipe = PipelineOrchestrator(cfg)
    pipe.experiment_dir = exp_dir
    dirs = {
        'root': exp_dir,
        'preparation': exp_dir / 'preparation',
        'training': exp_dir / 'training',
        'analysis': exp_dir / out_subdir,
        'cache': exp_dir / 'cache' if cfg.cache else None,
        'logs': exp_dir / 'logs',
    }
    fd, ps = pipe._load_prep_stats(pipe._discover_dataset_path(dirs))
    pipe._frame_dt_ps = fd
    pipe._prep_stride = ps

    out_dir = exp_dir / out_subdir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    args = pipe._create_analysis_args(dirs, str(model_path), out_dir)
    # Settings _create_analysis_args does not forward; analysis falls back to
    # defaults for them, which would not match a run that set them.
    for key in ('analysis_max_frames', 'continuous', 'angular_features', 'angular_bins'):
        if hasattr(cfg, key):
            setattr(args, key, getattr(cfg, key))
    lag = lag_from_name(exp_name)
    if lag is not None:  # the pipeline's lag(\d+)ns regex misses '50.0ns'
        args.lag_time = lag
    args.run_warnings = []
    link_caches(args, path_map)

    t0 = time.time()
    results = run_analysis(args)
    its = None
    its_file = out_dir / 'implied_timescales' / f"{cfg.protein_name}_its_data.npz"
    if its_file.exists():
        import numpy as np
        d = np.load(its_file)
        its = {'lag_times_ns': d['lag_times'].tolist(),
               'slowest_its_ns': d['its'][0].tolist() if d['its'].size else []}
    marker = {
        'exp_dir': str(exp_dir),
        'exp_name': exp_name,
        'model_path': str(model_path),
        'lag_time_ns': args.lag_time,
        'stride': args.stride,
        'seconds': round(time.time() - t0, 1),
        'n_kinetics_frames': int(len(results['kinetics_probs'])) if results.get('kinetics_probs') is not None else None,
        'warnings': args.run_warnings,
        'its': its,
    }
    with open(out_dir / MARKER, 'w') as f:
        json.dump(marker, f, indent=2, default=str)
    return marker


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('exp_dirs', nargs='+', type=Path)
    p.add_argument('--out_subdir', default='analysis_fullframe')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--force', action='store_true', help='redo analyses that have a marker')
    p.add_argument('--path_map', action='append', default=[], metavar='OLD=NEW',
                   help='prefix replacement for the data paths in config.yaml '
                        '(e.g. /mnt/hdd/data=$HOME/pygv_data); repeatable')
    a = p.parse_args(argv)
    path_map = [tuple(m.split('=', 1)) for m in a.path_map]

    failed = []
    for exp_dir in a.exp_dirs:
        exp_dir = exp_dir.resolve()
        jobs, missing = plan(exp_dir)
        print(f"\n### {exp_dir}: {len(jobs)} analyses, {len(missing)} without a model")
        for name, _ in missing:
            print(f"  NO MODEL: {name}")
        for name, model in jobs:
            done = (exp_dir / a.out_subdir / name / MARKER).exists()
            print(f"  {'done' if done and not a.force else 'todo'}: {name} <- {model}")
            if a.dry_run or (done and not a.force):
                continue
            try:
                m = run_one(exp_dir, name, model, a.out_subdir, path_map)
                print(f"  OK {name} in {m['seconds']} s; slowest ITS (ns): {m['its'] and m['its']['slowest_its_ns']}")
            except Exception as e:
                traceback.print_exc()
                failed.append(f"{exp_dir}/{name}: {type(e).__name__}: {e}")
    if failed:
        print("\nFAILED:\n  " + "\n  ".join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
