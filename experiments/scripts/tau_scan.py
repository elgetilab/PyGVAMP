#!/usr/bin/env python
"""τ test: is the GraphVAMPNet VAMP-2 gap a lag-time convention? (NEXT_STEPS §3)

Transfer evaluation, no retraining and no new inference. Each seed's full,
time-ordered state probabilities χ come from the full-frame re-analysis
(``analysis_fullframe/<lag>ns_<k>states/kinetics_probs.npz``, written by
``cluster_scripts/rerun_analysis_fullframe.py``). For every τ on a ladder this
scores VAMP-2 on

  * ``val`` — the validation pairs exactly as training built them: continuous
    pairs (t, t+τ) over the concatenated frames, ``random_split`` with
    ``torch.Generator().manual_seed(seed)``, train first then val;
  * ``all`` — every pair (t, t+τ) that stays inside one trajectory segment,

with two estimators each: ``concat`` (one VAMP-2 over all pairs) and
``perbatch`` (mean VAMP-2 over shuffled batches of ``batch_size`` pairs,
drop_last — the paper's number). The ``val``/stated-τ row reproduces what the
training log reported and is the validity check for using saved χ at all.

Per seed it also reports t₂(τ), the slowest implied timescale (the pipeline's
own estimator, pygv.utils.its.get_its), and τ*: where the val/perbatch curve crosses
the paper's value.

Caveat: models were trained at the stated τ and scored at others. τ* bounds the
paper's effective τ; it does not prove what τ they trained at.

Usage:
  python tau_scan.py --system villin --paper 3.78 --out OUT_DIR SEED_DIR [SEED_DIR ...]
  (optionally --reported reported.json with {seed_dir_suffix: {concat, perbatch}})
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from pygv.scores.vamp_score_v0 import VAMPScore
from pygv.utils.its import get_its

LADDERS = {
    'trpcage': [0.2, 0.4, 1, 2, 5, 10, 15, 20, 30, 50],
    'villin': [0.2, 0.4, 1, 2, 5, 10, 15, 20, 30, 50],
    'ntl9': [1, 2, 5, 10, 20, 50, 100, 150, 200, 300],
}


def find_probs(seed_dir: Path):
    hits = sorted(seed_dir.glob('*/analysis_fullframe/*/kinetics_probs.npz'))
    if len(hits) != 1:
        raise SystemExit(f'{seed_dir}: expected one kinetics_probs.npz, found {len(hits)}')
    return hits[0]


def vamp2(scorer, a, b):
    with torch.no_grad():
        return scorer(a, b).item()


def perbatch(scorer, chi, t0, gen, k, bs):
    perm = torch.randperm(len(t0), generator=gen)
    n = (len(perm) // bs) * bs
    idx = t0[perm[:n]].view(-1, bs)
    s = [vamp2(scorer, chi[r], chi[r + k]) for r in idx]
    return float(np.mean(s)), float(np.std(s)), len(s)


def t2_ns(probs, seg, dt, tau_ns):
    """Slowest ITS at τ with the pipeline's own estimator (pygv.utils.its.get_its:
    same Koopman estimate and eigenvalue guard as the reported timescales)."""
    its, _ = get_its(probs, [tau_ns], stride=1, timestep=dt, segment_lengths=seg)
    return float(its[0, 0])


def crossing(taus, vals, target):
    for (t0, v0), (t1, v1) in zip(zip(taus, vals), zip(taus[1:], vals[1:])):
        if (v0 - target) * (v1 - target) <= 0 and v0 != v1:
            return t0 + (target - v0) / (v1 - v0) * (t1 - t0)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('seed_dirs', nargs='+', type=Path)
    ap.add_argument('--system', required=True, choices=sorted(LADDERS))
    ap.add_argument('--paper', type=float, required=True, help='paper VAMP-2 (perbatch)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reported', type=Path, help='JSON of training-log scores per seed dir')
    ap.add_argument('--taus', type=float, nargs='*', help='override the τ ladder (ns)')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reported = json.loads(args.reported.read_text()) if args.reported else {}

    rows, summary = [], []
    for sd in args.seed_dirs:
        npz = find_probs(sd)
        cfg = yaml.safe_load((npz.parents[2] / 'config.yaml').read_text())
        stated = float(re.search(r'lag(\d+(?:\.\d+)?)ns', npz.parent.name).group(1))
        dt = float(cfg.get('timestep') or 0.2) * int(cfg.get('stride') or 1)
        seed, bs = int(cfg['seed']), int(cfg.get('batch_size') or 1000)
        val_frac = float(cfg.get('val_split', cfg.get('test_split', 0.3)))
        scorer = VAMPScore(epsilon=float(cfg.get('vamp_epsilon') or 1e-6), mode='regularize')

        z = np.load(npz)
        chi = torch.from_numpy(z['probs'].astype(np.float32))
        seg = np.asarray(z['segment_lengths'], dtype=np.int64)
        N = chi.shape[0]
        assert seg.sum() == N, (seg.sum(), N)
        starts = np.concatenate([[0], np.cumsum(seg)[:-1]])

        taus = sorted(set((args.taus or LADDERS[args.system]) + [stated]))
        res = {}
        for tau in taus:
            k = int(round(tau / dt))
            if k < 1 or abs(k * dt - tau) > 1e-6:
                continue
            # val: training's own pairs and split (continuous over concatenated frames)
            n_pairs = N - k
            n_val = int(n_pairs * val_frac)
            perm = torch.randperm(n_pairs, generator=torch.Generator().manual_seed(seed))
            val_t0 = perm[n_pairs - n_val:]
            # all: within-segment pairs only
            all_t0 = torch.from_numpy(np.concatenate(
                [np.arange(s, s + L - k) for s, L in zip(starts, seg) if L > k]))
            for name, t0 in (('val', val_t0), ('all', all_t0)):
                g = torch.Generator().manual_seed(1000 + seed)
                pm, ps, nb = perbatch(scorer, chi, t0, g, k, bs)
                row = dict(system=args.system, seed_dir=str(sd), seed=seed, stated_tau_ns=stated,
                           tau_ns=tau, set=name, n_pairs=len(t0), n_batches=nb,
                           concat=vamp2(scorer, chi[t0], chi[t0 + k]),
                           perbatch_mean=pm, perbatch_std=ps,
                           t2_ns=t2_ns(z['probs'], seg, dt, tau) if name == 'all' else None)
                rows.append(row)
                res[(tau, name)] = row
            print(f'{sd.name} τ={tau:g} val pb={res[(tau, "val")]["perbatch_mean"]:.4f} '
                  f'concat={res[(tau, "val")]["concat"]:.4f} | all pb={res[(tau, "all")]["perbatch_mean"]:.4f} '
                  f't2={res[(tau, "all")]["t2_ns"]:.0f}', flush=True)

        ts = [t for t in taus if (t, 'val') in res]
        rep = next((v for k_, v in reported.items() if k_.rstrip('/').endswith(f'{sd.parent.name}/{sd.name}')), None)
        summary.append(dict(
            seed_dir=str(sd), seed=seed, stated_tau_ns=stated, n_frames=N, n_segments=len(seg),
            reported=rep,
            recomputed_val_at_stated=dict(concat=res[(stated, 'val')]['concat'],
                                          perbatch=res[(stated, 'val')]['perbatch_mean']),
            tau_star_val_perbatch=crossing(ts, [res[(t, 'val')]['perbatch_mean'] for t in ts], args.paper),
            tau_star_all_concat=crossing(ts, [res[(t, 'all')]['concat'] for t in ts], args.paper),
        ))

    with open(args.out / f'tau_scan_{args.system}.csv', 'w') as f:
        cols = list(rows[0])
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join('' if r[c] is None else str(r[c]) for c in cols) + '\n')
    (args.out / f'tau_scan_{args.system}_summary.json').write_text(json.dumps(
        dict(system=args.system, paper=args.paper, seeds=summary), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
