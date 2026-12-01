#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Master Pipeline Orchestrator for PyGVAMP

This script orchestrates the complete VAMPNet pipeline:
1. Data Preparation
2. Training (multiple lag times and n_states)
3. Analysis

Supports configuration presets and selective re-running of pipeline stages.
"""

import math
import os
import re
import sys
import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

# Import pipeline components
from pygv.pipe.preparation import run_preparation
from pygv.pipe.training import run_training, TRAINING_MARKER
from pygv.pipe.analysis import run_analysis
from pygv.config import get_config, list_presets
from pygv.pipe.args import parse_pipeline_args
from pygv.utils.logging_utils import PipelineLogger
from pygv.utils.run_warnings import (record_warning, format_warning_summary,
                                     tag_warnings, RequiredResultError)

# Marker written into each analysis directory once analysis finishes.  Presence of
# output files is not sufficient evidence — see PipelineOrchestrator._analysis_is_complete.
ANALYSIS_MARKER = 'analysis_complete.json'

class PipelineOrchestrator:
    """
    Orchestrates the complete VAMPNet pipeline with caching and selective execution
    """

    def __init__(self, config):
        """
        Initialize pipeline orchestrator

        Parameters
        ----------
        config : BaseConfig
            Configuration object containing all pipeline parameters
        """
        self.config = config
        self.experiment_dir = None
        # Populated from dataset_stats.json once preparation has run (or been
        # discovered on a --resume / --skip_preparation pipeline).  Used by
        # auto-stride to compute per-lag subsampling without re-probing the
        # trajectory.
        self._frame_dt_ps = None
        self._prep_stride = None
        # Optional-output failures and recoverable fallbacks (W1).  Written to
        # pipeline_summary.json under "warnings" and repeated in the final summary.
        # Required-result failures are NOT collected here: they raise.
        self.warnings = []

    def setup_experiment_directory(self):
        """Create experiment directory structure.

        With --exp_name the directory is deterministic, so a requeued job lands in
        the same place and reuses its cache and finished phases. Without it the
        name is timestamped, and every restart starts from scratch — which is how
        the GTT sweep lost 11 attempts (job 877, 2026-08-03).
        """
        exp_name = getattr(self.config, 'exp_name', None)
        if exp_name:
            reusing = (Path(self.config.output_dir) / exp_name).is_dir()
            if reusing:
                print(f"Reusing existing experiment directory: {exp_name}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = f"exp_{self.config.protein_name}_{timestamp}"

        self.experiment_dir = Path(self.config.output_dir) / exp_name

        # Create subdirectories
        dirs = {
            'root': self.experiment_dir,
            'preparation': self.experiment_dir / 'preparation',
            'training': self.experiment_dir / 'training',
            'analysis': self.experiment_dir / 'analysis',
            'cache': self.experiment_dir / 'cache' if self.config.cache else None,
            'logs': self.experiment_dir / 'logs'
        }

        for name, path in dirs.items():
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)

        # Save configuration
        config_path = self.experiment_dir / 'config.yaml'
        self.config.to_yaml(str(config_path))

        print(f"Experiment directory created: {self.experiment_dir}")
        return dirs

    def run_preparation_phase(self, dirs):
        """
        Run data preparation phase.

        Returns
        -------
        tuple
            (dataset_path, recommended_n_states) where recommended_n_states
            is an int if state discovery ran, or None otherwise.
        """
        print("\n" + "=" * 60)
        print("PHASE 1: DATA PREPARATION")
        print("=" * 60)

        # Calculate optimal stride based on hurry mode
        if self.config.hurry:
            optimal_stride = self._calculate_optimal_stride()
            print(f"Hurry mode enabled: using stride={optimal_stride}")
            self.config.stride = optimal_stride

        # Run preparation
        prep_args = self._create_prep_args(dirs)
        prep_args.run_warnings = self.warnings
        dataset_path = run_preparation(prep_args)

        # Read back recommended n_states from state discovery if it ran, and
        # cache frame_dt_ps / prep stride for any auto-stride consumer.
        recommended_n_states = None
        stats = None
        stats_path = os.path.join(dataset_path, 'dataset_stats.json')
        if os.path.isfile(stats_path):
            # Required: it carries the discovered n_states and the frame timestep.
            # Ignoring a corrupt file would silently train at the default k.
            try:
                with open(stats_path) as f:
                    stats = json.load(f)
            except Exception as e:
                raise RequiredResultError(f"could not read {stats_path}: {e}") from e

        if stats is not None:
            if self.config.discover_states and 'state_discovery' in stats:
                recommended_n_states = stats['state_discovery'].get('recommended_n_states')
                if recommended_n_states is not None:
                    print(f"State discovery recommended n_states = {recommended_n_states}")
            params = stats.get('parameters') or {}
            self._frame_dt_ps = params.get('frame_dt_ps')
            self._prep_stride = params.get('stride')

        # If still unknown and a user-provided timestep exists, use it as frame_dt.
        if self._frame_dt_ps is None and self.config.timestep is not None:
            self._frame_dt_ps = float(self.config.timestep) * 1000.0
        if self._prep_stride is None:
            self._prep_stride = int(self.config.stride)

        return dataset_path, recommended_n_states

    def run_training_phase(self, dirs, dataset_path, trained_models=None):
        """
        Run training phase for all lag times and n_states combinations

        Returns dictionary of trained models
        """
        print("\n" + "=" * 60)
        print("PHASE 2: TRAINING")
        print("=" * 60)

        # Filled in place when given, so a caller still sees the models finished
        # before a failure (pipeline_summary.json of a failed run lists them).
        trained_models = {} if trained_models is None else trained_models

        # Get lag times and n_states lists
        lag_times = self.config.lag_times if isinstance(self.config.lag_times, list) else [self.config.lag_times]
        n_states_list = self.config.n_states_list if hasattr(self.config, 'n_states_list') else [self.config.n_states]

        total_experiments = len(lag_times) * len(n_states_list)
        print(f"Training {total_experiments} models:")
        print(f"  Lag times: {lag_times}")
        print(f"  N states: {n_states_list}")

        experiment_count = 0
        for lag_time in lag_times:
            for n_states in n_states_list:
                experiment_count += 1
                print(f"\n--- Experiment {experiment_count}/{total_experiments} ---")
                print(f"Lag time: {lag_time} ns, N states: {n_states}")

                # Create experiment-specific directory
                exp_name = f"lag{lag_time}ns_{n_states}states"
                exp_dir = dirs['training'] / exp_name
                exp_dir.mkdir(exist_ok=True)

                # Skip only if a PREVIOUS RUN FINISHED.  Testing for best_model.pt
                # is not sufficient: it is written on every validation improvement
                # from epoch 1, so an interrupted run leaves one behind and would be
                # silently accepted as a finished model (job 877, 2026-08-03).
                completed = self._completed_model_path(exp_dir)
                if completed is not None:
                    print(f"Model already complete: {completed}")
                    trained_models[exp_name] = str(completed)
                    continue

                # An interrupted run leaves its state in a timestamped run directory.
                # To continue it we must train back into THAT directory — a fresh
                # timestamp would never find the previous resume_state.pt.
                resume_run_name = None
                partial = self._partial_model_path(exp_dir)
                if partial is not None:
                    partial_run_dir = Path(partial).parent.parent
                    if getattr(self.config, 'resume_training', False):
                        resume_run_name = partial_run_dir.name
                        has_state = (partial_run_dir / 'models' / 'resume_state.pt').is_file()
                        print(f"Found INTERRUPTED training at {partial_run_dir} — "
                              + ("resuming from its resume_state.pt." if has_state else
                                 "no resume_state.pt (crash before the first --save_every "
                                 "boundary); restarting this model from epoch 0."))
                    else:
                        print(f"Found INTERRUPTED training at {partial} "
                              f"(no {TRAINING_MARKER}) — retraining from epoch 0. "
                              f"Pass --resume_training to continue it instead.")

                # Create training args
                train_args = self._create_train_args(
                    dirs,
                    dataset_path,
                    lag_time,
                    n_states,
                    exp_dir,
                    resume_run_name=resume_run_name,
                )

                # Run training
                # Required result: a failure propagates (non-zero exit).
                try:
                    model_path = run_training(train_args)
                except Exception as e:
                    print(f"Training FAILED for {exp_name}: {type(e).__name__}: {e}")
                    raise
                trained_models[exp_name] = str(model_path)
                print(f"Training completed: {model_path}")

        return trained_models

    def run_analysis_phase(self, dirs, trained_models, analysis_results=None):
        """
        Run analysis phase for all trained models
        """
        print("\n" + "=" * 60)
        print("PHASE 3: ANALYSIS")
        print("=" * 60)

        # Filled in place when given (see run_training_phase).
        analysis_results = {} if analysis_results is None else analysis_results

        for exp_name, model_path in trained_models.items():
            print(f"\nAnalyzing: {exp_name}")

            # Create analysis directory
            analysis_dir = dirs['analysis'] / exp_name
            analysis_dir.mkdir(exist_ok=True)

            # Analysis is the dominant cost (~3.5h vs ~12min training), so on resume
            # a finished one must not be redone — but only a marker proves it finished.
            if self._analysis_is_complete(analysis_dir):
                print(f"Analysis already complete: {analysis_dir}")
                analysis_results[exp_name] = self._restore_analysis_result(analysis_dir)
                continue

            # Create analysis args
            analysis_args = self._create_analysis_args(
                dirs,
                model_path,
                analysis_dir
            )

            # Run analysis.  Required results (transition matrix, diagnostics,
            # state structures, ITS, CK) raise out of run_analysis and abort the
            # pipeline; optional outputs are collected as warnings.
            results = self._run_one_analysis(exp_name, analysis_args)
            analysis_results[exp_name] = results
            self._write_analysis_marker(analysis_dir, exp_name, model_path, results)
            print(f"Analysis completed: {analysis_dir}")

        return analysis_results

    def _run_one_analysis(self, exp_name, analysis_args):
        """Run one analysis, collecting its optional-output warnings.

        Warnings recorded before a required-result failure are kept too, so the
        failed run's summary still lists them.
        """
        exp_warnings = []
        analysis_args.run_warnings = exp_warnings
        try:
            return run_analysis(analysis_args)
        except Exception as e:
            print(f"Analysis FAILED for {exp_name}: {type(e).__name__}: {e}")
            raise
        finally:
            self.warnings.extend(tag_warnings(exp_warnings, exp_name))

    def _calculate_optimal_stride(self):
        """
        Calculate optimal stride for hurry mode using actual trajectory timestep

        Tries stride=10 first, then reduces until compatible with lag times
        """
        max_stride = 50
        min_lag_time = min(self.config.lag_times) if isinstance(self.config.lag_times, list) else self.config.lag_times

        # Get timestep (user override or inferred from trajectory)
        if self.config.timestep is not None:
            timestep_ns = self.config.timestep
            print(f"Using user-specified timestep: {timestep_ns} ns")
        else:
            try:
                import mdtraj as md
                traj_iterator = md.iterload(self.config.traj_dir, top=self.config.top, chunk=2)
                first_chunk = next(traj_iterator)

                if len(first_chunk.time) < 2:
                    raise ValueError("Trajectory must have at least 2 frames to infer timestep")

                timestep_ps = first_chunk.time[1] - first_chunk.time[0]
                timestep_ns = timestep_ps / 1000.0

                print(f"Inferred trajectory timestep: {timestep_ps:.3f} ps ({timestep_ns:.6f} ns)")

            except Exception as e:
                # Recoverable fallback (hurry mode only picks a stride), recorded.
                record_warning(self.warnings, 'hurry_stride_timestep',
                               f"could not infer timestep from trajectory "
                               f"({type(e).__name__}: {e}); assumed 0.1 ns")
                timestep_ns = 0.1

        # Convert min_lag_time to same units (nanoseconds)
        min_lag_time_ns = min_lag_time

        # Try different stride values from max down to 1
        for stride in range(max_stride, 0, -1):
            effective_timestep_ns = timestep_ns * stride

            # Check if lag time is divisible by effective timestep
            # Use small epsilon for floating point comparison
            remainder = min_lag_time_ns % effective_timestep_ns

            if remainder < 1e-6 or abs(remainder - effective_timestep_ns) < 1e-6:
                print(f"Selected stride: {stride} (effective timestep: {effective_timestep_ns:.6f} ns)")
                return stride

        # If no compatible stride found, return 1 as fallback
        print(f"Warning: No compatible stride found. Using stride=1")
        return 1

    def _create_prep_args(self, dirs):
        """Create arguments for preparation phase"""
        args = argparse.Namespace()

        # Data paths
        args.traj_dir = self.config.traj_dir
        args.top = self.config.top
        args.file_pattern = self.config.file_pattern
        args.recursive = self.config.recursive

        # Processing parameters
        args.selection = self.config.selection
        args.stride = self.config.stride
        args.lag_time = min(self.config.lag_times) if isinstance(self.config.lag_times, list) else self.config.lag_time
        args.n_neighbors = self.config.n_neighbors
        args.node_embedding_dim = self.config.node_embedding_dim
        args.gaussian_expansion_dim = self.config.gaussian_expansion_dim
        args.distance_min = self.config.distance_min
        args.distance_max = self.config.distance_max
        args.gaussian_var = self.config.gaussian_var

        # Output
        args.output_dir = str(dirs['preparation'])
        args.cache_dir = str(dirs['cache']) if self.config.cache else None
        args.use_cache = self.config.cache

        # State discovery
        args.discover_states = self.config.discover_states
        args.g2v_embedding_dim = self.config.g2v_embedding_dim
        args.g2v_max_degree = self.config.g2v_max_degree
        args.g2v_epochs = self.config.g2v_epochs
        args.g2v_min_count = self.config.g2v_min_count
        args.g2v_umap_dim = self.config.g2v_umap_dim or [2, 3, 5, 6, 7]
        args.min_states = self.config.min_states
        args.max_states = self.config.max_states
        args.batch_size = self.config.batch_size
        args.timestep = self.config.timestep

        return args

    def _load_prep_stats(self, dataset_path):
        """
        Read frame_dt_ps and prep-level stride from dataset_stats.json.

        Returns
        -------
        tuple (frame_dt_ps or None, prep_stride or None)
        """
        if not dataset_path:
            return None, None
        stats_path = os.path.join(dataset_path, 'dataset_stats.json')
        if not os.path.isfile(stats_path):
            return None, None
        try:
            with open(stats_path) as f:
                stats = json.load(f)
        except Exception as e:
            # Required: a silently ignored corrupt file falls back to the config
            # stride, which need not be the stride the cache was built with.
            raise RequiredResultError(f"could not read {stats_path}: {e}") from e
        params = stats.get('parameters') or {}
        return params.get('frame_dt_ps'), params.get('stride')

    def _compute_auto_stride(self, lag_time_ns: float) -> int:
        """
        Compute per-lag runtime subsampling stride.

        Formula:   stride = max(1, floor(τ / (10 · cache_frame_dt)))
        where cache_frame_dt is the time between consecutive frames in the
        preprocessed cache = raw_frame_dt · prep_stride.

        Returns a runtime stride to be applied on top of the preprocessed
        cache's existing stride.  Never rebuilds the cache.
        """
        if self._frame_dt_ps is None or self._prep_stride is None:
            raise RuntimeError(
                "auto_stride is enabled but frame_dt_ps could not be determined. "
                "Either (a) pass --timestep <value_in_ns>, or (b) re-run "
                "preparation so dataset_stats.json contains frame_dt_ps."
            )
        cache_frame_dt_ps = self._frame_dt_ps * self._prep_stride
        lag_ps = float(lag_time_ns) * 1000.0
        runtime_stride = max(1, int(math.floor(lag_ps / (10.0 * cache_frame_dt_ps))))
        return runtime_stride

    def _create_train_args(self, dirs, dataset_path, lag_time, n_states, exp_dir,
                           resume_run_name=None):
        """Create arguments for training phase.

        ``resume_run_name`` pins the run subdirectory to an interrupted run's own
        timestamped directory, so its resume_state.pt is found. Left None, training
        creates a fresh timestamped run directory as usual.
        """
        # Start with config as base
        args = argparse.Namespace(**self.config.to_dict())

        # Override specific parameters
        args.lag_time = lag_time
        args.n_states = n_states
        args.output_dir = str(exp_dir)
        if resume_run_name is not None:
            args.run_name = resume_run_name
        args.cache_dir = dataset_path if self.config.cache else None
        args.use_cache = self.config.cache

        # Per-lag runtime subsample (Phase 2: auto-stride).  Stride is fixed
        # within a single lag time (including all retrain rounds) — it only
        # varies when lag_time varies.
        if getattr(self.config, 'auto_stride', False):
            runtime_stride = self._compute_auto_stride(lag_time)
            cache_frame_dt_ps = self._frame_dt_ps * self._prep_stride
            print(
                f"Auto-stride: τ={lag_time:g}ns, frame_dt={cache_frame_dt_ps:g}ps, "
                f"stride={runtime_stride}"
            )
        else:
            runtime_stride = 1
        args.runtime_stride = runtime_stride

        return args

    def _create_analysis_args(self, dirs, model_path, analysis_dir):
        """Create arguments for analysis phase"""
        args = argparse.Namespace()

        # Model and data
        args.model_path = model_path
        args.traj_dir = self.config.traj_dir
        args.top = self.config.top
        args.file_pattern = self.config.file_pattern

        # Processing parameters (match training)
        args.selection = self.config.selection
        # args.stride is set at the end of this method — see the note there.
        args.n_neighbors = self.config.n_neighbors
        args.node_embedding_dim = self.config.node_embedding_dim
        args.gaussian_expansion_dim = self.config.gaussian_expansion_dim
        args.distance_min = self.config.distance_min
        args.distance_max = self.config.distance_max
        args.gaussian_var = self.config.gaussian_var

        # Analysis parameters
        args.analysis_dir = str(analysis_dir)
        args.protein_name = self.config.protein_name
        args.batch_size = self.config.batch_size
        args.cpu = self.config.cpu
        args.cache_dir = str(dirs['cache']) if self.config.cache else None

        # Timestep override
        args.timestep = self.config.timestep

        # PyMOL executable for the optional ensemble images (None -> PATH)
        args.pymol = getattr(self.config, 'pymol', None)
        args.kinetics_max_frames = getattr(self.config, 'kinetics_max_frames', None)

        # State diagnostics parameters
        args.population_threshold = self.config.population_threshold
        args.jsd_threshold = self.config.jsd_threshold

        # Visualization topology (full protein, no water/lipids)
        args.viz_topology = None
        dataset_path = self._discover_dataset_path(dirs)
        if dataset_path:
            viz_path = os.path.join(dataset_path, 'visualization_topology.pdb')
            if os.path.isfile(viz_path):
                args.viz_topology = viz_path

        # Get lag_time from model path
        match = re.search(r'lag(\d+)ns', str(model_path))
        if match:
            args.lag_time = float(match.group(1))
        else:
            args.lag_time = self.config.lag_times[0] if isinstance(self.config.lag_times,
                                                                   list) else self.config.lag_time

        # Analysis runs on the PREPROCESSING time grid — the stride the cache on
        # disk was actually built with.  It must NOT be multiplied by auto-stride's
        # runtime_stride, which is a pair subsample: VAMPNetDataset applies it to the
        # (t0, t1) index lists after the pairs are built, leaving the time grid
        # untouched (vampnet_dataset.py:184-190).  Training's time resolution is
        # therefore the prep stride too, so this is what "match training" means.
        #
        # Folding runtime_stride in here (the behaviour until 2026-08-03) coarsened
        # the analysis grid and broke two things:
        #   * lag validation — τ=50 ns on GTT became 50000ps % 4000ps != 0 and Phase 3
        #     died with "cannot be achieved with timestep of 200.0 ps and stride of 20"
        #     (job 877 task 3, and job 861 task 5 before it);
        #   * cache reuse — analysis looked for ..._str20_cont.pkl while prep had
        #     written ..._str10_cont.pkl, so every lag with runtime_stride > 1
        #     (τ=50, 100, 500) rebuilt the entire dataset.
        # Analysis cost is already bounded by --analysis_max_frames, not by stride.
        args.stride = self._prep_stride or self.config.stride

        return args

    def _read_training_marker(self, model_dir: Path) -> Optional[dict]:
        """Read a training completion marker, or None if absent/unreadable."""
        marker_path = Path(model_dir) / TRAINING_MARKER
        if not marker_path.is_file():
            return None
        try:
            with open(marker_path) as f:
                return json.load(f)
        except Exception as e:
            # Recoverable: treating the run as incomplete retrains it (safe, only
            # slower).  Recorded so a retrain from scratch is never a mystery.
            record_warning(self.warnings, 'training_marker_unreadable',
                           f"{marker_path}: {type(e).__name__}: {e}; treating as incomplete")
            return None

    def _marker_satisfies_request(self, marker: dict) -> bool:
        """Does a finished run cover what is being asked for now?

        The marker is only written after the epoch loop returns, so its presence
        already proves the run was not interrupted.  The remaining question is
        whether it was trained to at least the currently requested budget — a run
        that finished 50 epochs does not satisfy a later request for 100.

        An early-stopped run DOES satisfy the request: it converged, and rerunning
        it would just early-stop again.
        """
        requested_now = int(getattr(self.config, 'epochs', 0))
        marker_budget = int(marker.get('epochs_requested') or 0)
        if marker_budget >= requested_now:
            return True
        print(f"  marker was trained to a {marker_budget}-epoch budget but "
              f"{requested_now} epochs are requested now — retraining.")
        return False

    def _completed_model_path(self, exp_dir: Path) -> Optional[str]:
        """Path to a model from a run that FINISHED, or None.

        Checks newest-first so a re-run supersedes an older one.
        """
        for model_path in sorted(Path(exp_dir).glob('*/models/best_model.pt'), reverse=True):
            marker = self._read_training_marker(model_path.parent)
            if marker is not None and self._marker_satisfies_request(marker):
                return str(model_path)
        # Orchestrator's own flat layout
        flat = Path(exp_dir) / 'best_model.pt'
        if flat.exists():
            marker = self._read_training_marker(exp_dir)
            if marker is not None and self._marker_satisfies_request(marker):
                return str(flat)
        return None

    def _partial_model_path(self, exp_dir: Path) -> Optional[str]:
        """Path to a model left behind by an INTERRUPTED run, or None."""
        for model_path in sorted(Path(exp_dir).glob('*/models/best_model.pt'), reverse=True):
            if self._read_training_marker(model_path.parent) is None:
                return str(model_path)
        return None

    def _restore_analysis_result(self, analysis_dir: Path) -> dict:
        """Rebuild the analysis result a skipped (already-complete) analysis would return.

        Only the fields :meth:`_run_retrain_loop` consumes are restored — the verdict
        and the recommended k.  Returning a bare stub here instead would leave
        ``diagnostic_report`` as None, and the retrain loop skips any experiment
        whose report is None, silently turning resume into "no retraining".
        """
        result = {'analysis_dir': str(analysis_dir), 'skipped': 'already_complete'}
        marker_path = Path(analysis_dir) / ANALYSIS_MARKER
        try:
            with open(marker_path) as f:
                marker = json.load(f)
        except Exception as e:
            # Required: without the marker's verdict the retrain loop is silently
            # disabled for this experiment (see above).  The marker is written
            # atomically, so an unreadable one means real damage.
            raise RequiredResultError(
                f"could not read analysis marker {marker_path}: {e}. Delete it to "
                f"re-run this analysis.") from e

        # Optional-output warnings of the original run stay visible on resume.
        exp_name = marker.get('exp_name') or Path(analysis_dir).name
        self.warnings.extend(tag_warnings(marker.get('warnings') or [], exp_name))

        diag = marker.get('diagnostic')
        if diag is None:
            return result

        report = argparse.Namespace(
            recommendation=diag.get('recommendation'),
            effective_n_states=diag.get('effective_n_states'),
            original_n_states=diag.get('original_n_states'),
        )
        result['diagnostic_report'] = report
        print(f"  restored diagnostic verdict: {report.recommendation} "
              f"(effective_n_states={report.effective_n_states})")
        return result

    def _analysis_is_complete(self, analysis_dir: Path) -> bool:
        """True only if a previous analysis of this model ran to completion.

        Output files alone are not evidence: job 877 task 3 exited 0 with an
        analysis directory created and empty, because Phase 3 raised and the
        pipeline swallowed it.
        """
        return (Path(analysis_dir) / ANALYSIS_MARKER).is_file()

    def _write_analysis_marker(self, analysis_dir: Path, exp_name: str, model_path: str,
                               results: Optional[dict] = None):
        """Record that an analysis finished (see :meth:`_analysis_is_complete`).

        The state-reduction verdict is persisted alongside, because
        :meth:`_run_retrain_loop` reads it off the in-memory analysis results.  A
        resumed run that skips a finished analysis must still be able to act on that
        analysis's verdict — otherwise resume would silently disable the retrain
        loop, which is the capability this sweep exists to measure.
        """
        report = (results or {}).get('diagnostic_report')
        marker = {
            'exp_name': exp_name,
            'model_path': str(model_path),
            'completed_at': datetime.now().isoformat(),
            'warnings': [
                {'source': w.get('source'), 'message': w.get('message')}
                for w in ((results or {}).get('warnings') or [])
            ],
            'diagnostic': None if report is None else {
                'recommendation': getattr(report, 'recommendation', None),
                'effective_n_states': getattr(report, 'effective_n_states', None),
                'original_n_states': getattr(report, 'original_n_states', None),
            },
        }
        marker_path = Path(analysis_dir) / ANALYSIS_MARKER
        tmp = str(marker_path) + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(marker, f, indent=2)
        os.replace(tmp, marker_path)

    def _discover_trained_models(self, dirs) -> dict:
        """Scan training directory for FINISHED models.

        This feeds the analysis phase, including for retrained models produced by
        the JSD loop (``lag10ns_9states_retrained`` and friends), which
        run_training_phase never iterates over.  It must apply the same completion
        rule as run_training_phase: a bare best_model.pt is written on every
        validation improvement from epoch 1, so an interrupted retrain round would
        otherwise be analysed and reported as a converged k.
        """
        trained_models = {}
        training_dir = dirs['training']
        if not training_dir.exists():
            return trained_models
        for exp_dir in sorted(training_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            completed = self._completed_model_path(exp_dir)
            if completed is not None:
                trained_models[exp_dir.name] = completed
            elif self._partial_model_path(exp_dir) is not None:
                print(f"Skipping {exp_dir.name}: training was interrupted "
                      f"(no {TRAINING_MARKER}).")
        return trained_models

    def _discover_dataset_path(self, dirs) -> Optional[str]:
        """Find existing dataset in preparation directory."""
        prep_dir = dirs['preparation']
        if not prep_dir.exists():
            return None
        # Preparation creates timestamped subdirs with dataset files
        candidates = sorted(prep_dir.iterdir())
        for c in reversed(candidates):  # latest first
            if c.is_dir() and (c / 'dataset_stats.json').exists():
                return str(c)
        # Fallback: the prep dir itself if it contains data
        if (prep_dir / 'dataset_stats.json').exists():
            return str(prep_dir)
        return None

    def _newest_experiment_dir(self) -> Optional[Path]:
        """Newest exp_* directory under output_dir, or None if there is none."""
        out = Path(self.config.output_dir)
        if not out.is_dir():
            return None
        candidates = [d for d in out.iterdir() if d.is_dir() and d.name.startswith('exp_')]
        if not candidates:
            return None
        return sorted(candidates, key=lambda d: d.name)[-1]

    def resume_experiment_directory(self, experiment_dir: str) -> dict:
        """Resume from an existing experiment directory.

        ``--resume auto`` picks the newest exp_* directory, which is what a
        requeued job wants: it cannot know the timestamp its first attempt used.
        """
        if str(experiment_dir).lower() == 'auto':
            newest = self._newest_experiment_dir()
            if newest is None:
                print("--resume auto: no existing experiment directory found; "
                      "starting a new one.")
                return self.setup_experiment_directory()
            print(f"--resume auto: resolved to {newest.name}")
            exp_path = newest
        else:
            exp_path = Path(experiment_dir)
        # Resolve relative names against output_dir
        if not exp_path.is_absolute():
            exp_path = Path(self.config.output_dir) / exp_path
        self.experiment_dir = exp_path
        dirs = {
            'root': self.experiment_dir,
            'preparation': self.experiment_dir / 'preparation',
            'training': self.experiment_dir / 'training',
            'analysis': self.experiment_dir / 'analysis',
            'cache': self.experiment_dir / 'cache' if self.config.cache else None,
            'logs': self.experiment_dir / 'logs',
        }
        for name, path in dirs.items():
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)
        print(f"Resuming experiment: {self.experiment_dir}")
        return dirs

    def _cleanup_dataset(self, dataset_path):
        """Remove dataset files if not caching"""
        print(f"Cleaning up dataset: {dataset_path}")
        try:
            if os.path.isfile(dataset_path):
                os.remove(dataset_path)
            elif os.path.isdir(dataset_path):
                import shutil
                shutil.rmtree(dataset_path)
        except Exception as e:
            record_warning(self.warnings, 'dataset_cleanup', e)

    def _run_retrain_loop(self, dirs, dataset_path, trained_models,
                          analysis_results, max_retrain=2):
        """
        Automatic retrain loop driven by the state-reduction diagnostic.

        For every experiment whose initial analysis recommends ``"retrain"``,
        the loop pops the recommended ``effective_n_states`` off a pending
        queue, trains a new model at that k, re-analyses, and decides whether
        to queue another round.  Three termination signals:

        1. **Convergence (rule (a))**: when ``config.convergence_check`` is
           True (the default) and the diagnostic's new
           ``effective_n_states`` equals the ``n_states`` just trained, the
           loop stops for that experiment — the diagnostic is "pointing at"
           the current model.  This short-circuits even when
           ``recommendation`` is still ``"retrain"`` (e.g. due to nonempty
           ``merge_groups``/``underpopulated`` flags), which is the correct
           behaviour under Phase 4's policy.
        2. **Exhaustion**: when ``max_retrain`` rounds have been executed
           and the diagnostic still recommends retrain.  The loop logs a
           ``WARNING:`` line and keeps the last-trained model.
        3. **Natural stop**: when the diagnostic recommends ``"keep"`` on
           the most recent model.

        Warm-start integration (Phase 3): when ``config.warm_start_retrains``
        is True (the default after Phase 4), each retrain round reuses the
        previous experiment's encoder + embedding + BatchNorm running stats
        via :meth:`VAMPNet.warm_restart_with_new_k` /
        :meth:`RevVAMPNet.warm_restart_with_new_k` instead of rebuilding the
        model from scratch.  The optimizer and LR schedule are always
        reinitialised.  On any load/restart failure the loop falls back to
        the full-rebuild path with a printed notice.

        Mutates ``trained_models`` and ``analysis_results`` in-place.

        Parameters
        ----------
        dirs : dict
            Experiment directory structure (requires 'training', 'analysis',
            'preparation', 'cache' entries as produced by
            :meth:`setup_experiment_directory`).
        dataset_path : str
            Path to the prepared dataset (the same path produced by the
            preparation phase; used to re-create training datasets per lag).
        trained_models : dict
            Maps ``exp_name`` -> ``model_path``.  Updated with retrained
            models as the loop progresses.
        analysis_results : dict
            Maps ``exp_name`` -> results dict (must contain a
            ``"diagnostic_report"`` key).  Updated with retrained analysis.
        max_retrain : int, default=2
            Safety cap on retrain iterations per experiment.  In practice
            callers pass ``config.max_retrains`` (5 by default after Phase 4);
            the kwarg default is kept at 2 for backward-compatibility with
            callers that predate the policy change.
        """
        # Short-circuit: max_retrain <= 0 disables the retrain loop entirely.
        # This is the "strict reproduction" switch — callers with a fixed k
        # (--no_discover_states --n_states K) can set max_retrains=0 to
        # guarantee no automatic shrinking.
        if max_retrain is not None and int(max_retrain) <= 0:
            return

        # Collect experiments that need retraining from the initial analysis
        pending = []
        for exp_name, results in list(analysis_results.items()):
            report = results.get("diagnostic_report")
            if report is not None and getattr(report, "recommendation", None) == "retrain":
                pending.append((exp_name, report.effective_n_states, 0))

        if not pending:
            return

        print("\n" + "=" * 60)
        print("PHASE 3b: AUTOMATIC RETRAINING")
        print("=" * 60)

        while pending:
            exp_name, new_n_states, iteration = pending.pop(0)

            # Extract lag_time from the original exp_name
            match = re.search(r'lag([\d.]+)ns', exp_name)
            if not match:
                print(f"Could not parse lag_time from '{exp_name}', skipping retrain.")
                continue
            lag_time = float(match.group(1))

            # Build retrained exp_name with suffix
            suffix = "_retrained" if iteration == 0 else f"_retrained{iteration + 1}"
            retrained_exp = f"lag{lag_time:g}ns_{new_n_states}states{suffix}"

            print(f"\n--- Retraining: {exp_name} -> {retrained_exp} "
                  f"(n_states {exp_name} -> {new_n_states}, iteration {iteration + 1}/{max_retrain}) ---")

            # Create training directory
            exp_dir = dirs['training'] / retrained_exp
            exp_dir.mkdir(exist_ok=True)

            # Train
            train_args = self._create_train_args(
                dirs, dataset_path, lag_time, new_n_states, exp_dir
            )
            # Warm-start branch: preserve encoder+embedding (+BN running stats)
            # from the parent experiment's model and only swap the classifier head.
            pre_built_model = None
            if getattr(self.config, 'warm_start_retrains', False):
                parent_model_path = trained_models.get(exp_name)
                if parent_model_path is None:
                    print(f"Warm-start requested but parent model for '{exp_name}' not found; "
                          f"falling back to full rebuild.")
                else:
                    try:
                        import torch as _torch
                        device = _torch.device("cpu" if self.config.cpu else
                                               "cuda" if _torch.cuda.is_available() else "cpu")
                        pre_built_model = _torch.load(
                            parent_model_path, map_location=device, weights_only=False
                        )
                        pre_built_model.warm_restart_with_new_k(new_n_states)
                        print(f"Warm-restart: loaded '{parent_model_path}', "
                              f"swapped classifier to n_states={new_n_states}.")
                    except Exception as e:
                        # Recoverable fallback: the retrain still runs, from scratch.
                        record_warning(self.warnings, 'warm_start_fallback',
                                       f"{retrained_exp}: {type(e).__name__}: {e}; "
                                       f"fell back to full rebuild")
                        pre_built_model = None
            # Required results: retrain training and analysis failures propagate.
            try:
                model_path = run_training(train_args, pre_built_model=pre_built_model)
            except Exception as e:
                print(f"Retrain training FAILED for {retrained_exp}: {type(e).__name__}: {e}")
                raise
            trained_models[retrained_exp] = str(model_path)
            print(f"Retrain training completed: {model_path}")

            # Analyze
            analysis_dir = dirs['analysis'] / retrained_exp
            analysis_dir.mkdir(exist_ok=True)
            analysis_args = self._create_analysis_args(dirs, model_path, analysis_dir)
            results = self._run_one_analysis(retrained_exp, analysis_args)
            analysis_results[retrained_exp] = results
            print(f"Retrain analysis completed: {analysis_dir}")

            # Decide whether to queue another retrain.
            report = results.get("diagnostic_report")
            if report is None:
                continue
            recommended_k = getattr(report, "effective_n_states", None)
            recommendation = getattr(report, "recommendation", None)

            # Rule (a) convergence: if the diagnostic's recommended k matches
            # the k we just trained, the loop has converged — stop even if
            # the recommendation string is still "retrain" (which can happen
            # when merge_groups or underpopulated is nonempty).
            if (getattr(self.config, 'convergence_check', True)
                    and recommended_k == new_n_states):
                print(f"Convergence: recommended k={recommended_k} matches trained "
                      f"n_states; stopping retrains for '{retrained_exp}'.")
                continue

            if recommendation == "retrain" and iteration + 1 < max_retrain:
                print(f"Retrained model recommends another retrain "
                      f"(effective_n_states={recommended_k}). "
                      f"Queuing iteration {iteration + 2}/{max_retrain}.")
                pending.append((retrained_exp, recommended_k, iteration + 1))
            elif recommendation == "retrain":
                print(f"WARNING: retrain loop exhausted ({max_retrain} iterations) "
                      f"without convergence for '{retrained_exp}'.  Using the last "
                      f"trained model (n_states={new_n_states}); latest recommendation "
                      f"was k={recommended_k}.")

    def run_complete_pipeline(self, skip_preparation=False, skip_training=False,
                              only_analysis=False, resume=None):
        """Run the complete pipeline with optional phase skipping and resume support."""
        # Setup dirs early so we have the logs directory
        if resume:
            dirs = self.resume_experiment_directory(resume)
        else:
            dirs = self.setup_experiment_directory()

        # Start logging
        self._logger = PipelineLogger(log_dir=str(dirs['logs']))
        self._logger.start()

        trained_models = {}
        analysis_results = {}
        error = None
        try:
            print("=" * 60)
            print("STARTING PYGVAMP PIPELINE")
            print("=" * 60)
            print(f"Protein: {self.config.protein_name}")
            print(f"Model: {self.config.encoder_type}")
            print(f"Preset: {getattr(self.config, 'preset', 'custom')}")
            print(f"Cache: {self.config.cache}")
            print(f"Hurry mode: {self.config.hurry}")

            dataset_path = None

            # Phase 1: Preparation
            if not skip_preparation and not only_analysis:
                dataset_path, recommended_n_states = self.run_preparation_phase(dirs)
                # Use discovered n_states if no explicit list was provided
                if recommended_n_states is not None and not hasattr(self.config, '_n_states_from_cli'):
                    print(f"Using discovered n_states = {recommended_n_states}")
                    self.config.n_states_list = [recommended_n_states]
            else:
                print("Skipping preparation phase.")
                dataset_path = self._discover_dataset_path(dirs)
                # When preparation is skipped we still need frame_dt_ps for any
                # auto-stride consumer.  Read it from the existing dataset_stats.json.
                fd, ps = self._load_prep_stats(dataset_path)
                if fd is not None:
                    self._frame_dt_ps = fd
                if ps is not None:
                    self._prep_stride = ps
                if self._frame_dt_ps is None and self.config.timestep is not None:
                    self._frame_dt_ps = float(self.config.timestep) * 1000.0
                if self._prep_stride is None:
                    self._prep_stride = int(self.config.stride)

            # Fail loudly if auto-stride is requested but we still have no frame_dt.
            if getattr(self.config, 'auto_stride', False) and self._frame_dt_ps is None:
                raise RuntimeError(
                    "--auto_stride requires a known frame_dt.  Either (a) pass "
                    "--timestep <value_in_ns>, or (b) run preparation on a trajectory "
                    "whose time metadata can be inferred, so dataset_stats.json "
                    "records frame_dt_ps."
                )

            # Phase 2: Training
            if not skip_training and not only_analysis:
                if dataset_path is None:
                    raise RequiredResultError(
                        "No dataset found. Run preparation first or provide --cache.")
                self.run_training_phase(dirs, dataset_path, trained_models)
            else:
                print("Skipping training phase.")

            # Discover all trained models (merges with any just-trained ones)
            discovered = self._discover_trained_models(dirs)
            trained_models = {**discovered, **trained_models}  # just-trained wins on conflict

            # Phase 3: Analysis
            if trained_models:
                self.run_analysis_phase(dirs, trained_models, analysis_results)
            else:
                print("No trained models found. Run training first.")

            # Phase 3b: Automatic retraining (skip when only running analysis)
            if analysis_results and dataset_path and not only_analysis:
                self._run_retrain_loop(
                    dirs, dataset_path, trained_models, analysis_results,
                    max_retrain=int(getattr(self.config, 'max_retrains', 2)),
                )

            # A run that analysed nothing has produced no result, whatever the
            # reason (job 877 task 3 exited 0 with analysis_completed: []).
            if not analysis_results:
                raise RequiredResultError(
                    "No analysis completed (analysis_completed is empty).")

            # Save summary
            self._save_pipeline_summary(dirs, trained_models, analysis_results)

            return {
                'experiment_dir': self.experiment_dir,
                'trained_models': trained_models,
                'analysis_results': analysis_results,
                'warnings': list(self.warnings),
            }
        except BaseException as e:
            error = e
            traceback.print_exc()
            try:
                self._save_pipeline_summary(dirs, trained_models, analysis_results, error=e)
            except Exception as save_err:  # never mask the original failure
                print(f"Could not write pipeline_summary.json: {save_err}")
            raise
        finally:
            self._print_final_summary(trained_models, analysis_results, error)
            self._logger.stop()

    def _print_final_summary(self, trained_models, analysis_results, error):
        """Last thing in the log: status, results, every recorded warning."""
        print("\n" + "=" * 60)
        print("PIPELINE FAILED" if error is not None else "PIPELINE COMPLETED")
        print("=" * 60)
        print(f"Results: {self.experiment_dir}")
        print(f"Trained models: {len(trained_models)}; "
              f"analysis completed: {list(analysis_results.keys())}")
        warning_block = format_warning_summary(self.warnings)
        if warning_block:
            print(warning_block)
        else:
            print("No warnings.")
        if error is not None:
            print(f"ERROR: {type(error).__name__}: {error}")
        log_path = getattr(getattr(self, '_logger', None), 'log_path', None)
        if log_path:
            print(f"Log file: {log_path}")

    def _save_pipeline_summary(self, dirs, trained_models, analysis_results, error=None):
        """Save pipeline execution summary.

        ``status`` is ``"completed"`` or ``"failed"``; ``error`` names the
        required-result failure that stopped the run; ``warnings`` lists every
        optional-output failure (and recoverable fallback) that did not.
        """
        summary = {
            'timestamp': datetime.now().isoformat(),
            'status': 'failed' if error is not None else 'completed',
            'error': None if error is None else f"{type(error).__name__}: {error}",
            'config': self.config.to_dict(),
            'trained_models': trained_models,
            'analysis_completed': list(analysis_results.keys()),
            'warnings': list(self.warnings),
        }

        summary_path = self.experiment_dir / 'pipeline_summary.json'
        tmp = str(summary_path) + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        os.replace(tmp, summary_path)


SUPPORTED_TOPOLOGY_EXTENSIONS = {
    '.pdb', '.pdb.gz', '.gro',
    '.pdbx', '.pdbx.gz', '.mmcif', '.mmcif.gz', '.cif', '.cif.gz',
}


def validate_topology_file(top_path: str):
    """
    Validate that the topology file has coordinates (required for standalone loading).

    Topology-only formats like .psf (CHARMM/NAMD), .prmtop (AMBER) are not supported
    because several pipeline steps need to load the file with md.load() which requires
    coordinates.

    Raises
    ------
    SystemExit
        If the topology file extension is not supported.
    """
    import sys
    ext = ''.join(Path(top_path).suffixes).lower()  # handles .pdb.gz
    if ext not in SUPPORTED_TOPOLOGY_EXTENSIONS:
        sys.exit(
            f"Error: Topology file '{top_path}' has unsupported extension '{ext}'.\n"
            f"The pipeline requires a topology file with coordinates.\n"
            f"Supported formats: {', '.join(sorted(SUPPORTED_TOPOLOGY_EXTENSIONS))}\n"
            f"Topology-only formats (.psf, .prmtop) are not supported.\n"
            f"Hint: Convert your topology to PDB, e.g.:\n"
            f"  mdtraj: md.load('traj.dcd', top='file.psf')[0].save_pdb('topology.pdb')\n"
            f"  VMD:    mol load psf file.psf; animate write pdb topology.pdb"
        )


def _warn_if_timestep_unreasonable(timestep_ns: float, n_traj_files: int):
    """
    Print a warning if the inferred timestep looks suspiciously large or small.

    Some MD engines (notably NAMD) write XTC/DCD time metadata in non-standard
    units (e.g. femtoseconds instead of picoseconds), causing a 1000x error.
    """
    if timestep_ns >= 10.0:
        print(
            f"\n{'=' * 60}\n"
            f"WARNING: Inferred timestep is {timestep_ns:.1f} ns per frame.\n"
            f"This is unusually large and may indicate incorrect time metadata\n"
            f"in the trajectory file (common with NAMD/CHARMM trajectories).\n"
            f"\n"
            f"If this is wrong, re-run with --timestep <correct_value_in_ns>\n"
            f"For example: --timestep 0.2  (for 0.2 ns = 200 ps between frames)\n"
            f"{'=' * 60}\n"
        )
    elif timestep_ns <= 1e-6:
        print(
            f"\n{'=' * 60}\n"
            f"WARNING: Inferred timestep is {timestep_ns:.2e} ns per frame.\n"
            f"This is unusually small and may indicate incorrect time metadata.\n"
            f"\n"
            f"If this is wrong, re-run with --timestep <correct_value_in_ns>\n"
            f"{'=' * 60}\n"
        )


def validate_lag_times(config, warnings=None):
    """
    Validate that all requested lag times are compatible with the trajectory timestep.

    Loads 2 frames from the first trajectory file to infer the timestep, then
    checks that each lag time is an exact multiple of (timestep * stride).

    If the timestep cannot be inferred the check is skipped; that is recorded
    in ``warnings`` (a run-warnings sink, see pygv.utils.run_warnings).

    Raises
    ------
    SystemExit
        If any lag time is incompatible.
    """
    import sys
    import mdtraj as md
    from pygv.utils.pipe_utils import find_trajectory_files

    lag_times = config.lag_times if isinstance(config.lag_times, list) else [config.lag_times]
    stride = config.stride
    timestep_override_ns = getattr(config, 'timestep', None)

    traj_files = find_trajectory_files(config.traj_dir, file_pattern=config.file_pattern)
    if not traj_files:
        sys.exit(f"Error: No trajectory files found in {config.traj_dir} "
                 f"matching '{config.file_pattern}'")

    if timestep_override_ns is not None:
        timestep_ps = timestep_override_ns * 1000.0
        print(f"Using user-specified timestep: {timestep_override_ns} ns ({timestep_ps:.0f} ps)")
    else:
        try:
            traj_iter = md.iterload(traj_files[0], top=config.top, chunk=2)
            first_chunk = next(traj_iter)
            if len(first_chunk.time) < 2:
                record_warning(warnings, 'lag_time_validation_skipped',
                               "could not infer timestep (need at least 2 frames)")
                return
            timestep_ps = float(first_chunk.time[1] - first_chunk.time[0])
        except Exception as e:
            # Validation is a pre-flight check; the dataset build re-derives the
            # timestep and fails on an incompatible lag, so skipping is recorded,
            # not fatal.
            record_warning(warnings, 'lag_time_validation_skipped',
                           f"could not infer timestep from trajectory: "
                           f"{type(e).__name__}: {e}")
            return

        # Sanity check: warn if inferred timestep seems unreasonable
        timestep_ns_inferred = timestep_ps / 1000.0
        _warn_if_timestep_unreasonable(timestep_ns_inferred, len(traj_files))

    effective_timestep_ps = timestep_ps * stride
    effective_timestep_ns = effective_timestep_ps / 1000.0

    invalid = []
    for lag in lag_times:
        lag_ps = lag * 1000.0
        remainder = lag_ps % effective_timestep_ps
        if remainder > 1e-6 and abs(remainder - effective_timestep_ps) > 1e-6:
            closest = round(lag_ps / effective_timestep_ps) * effective_timestep_ns
            invalid.append((lag, closest))

    if invalid:
        msg = (f"Error: Some lag times are not compatible with the trajectory.\n"
               f"  Trajectory timestep: {timestep_ps:.0f} ps ({effective_timestep_ns:.1f} ns)\n"
               f"  Stride: {stride}\n"
               f"  Effective timestep: {effective_timestep_ps:.0f} ps ({effective_timestep_ns:.1f} ns)\n"
               f"\n"
               f"  Invalid lag times:\n")
        for lag, closest in invalid:
            msg += f"    {lag} ns  ->  closest valid: {closest:.1f} ns\n"
        msg += (f"\n"
                f"  Valid lag times must be multiples of {effective_timestep_ns:g} ns.\n"
                f"  Example valid values: "
                + ", ".join(f"{effective_timestep_ns * i:g}" for i in range(1, 6))
                + ", ...")
        sys.exit(msg)

    print(f"Lag time validation passed: {lag_times} "
          f"(timestep={effective_timestep_ns:.1f} ns, stride={stride})")


def _print_dry_run_summary(config, args):
    """Print a summary of what the pipeline would do without running anything."""
    from pygv.utils.pipe_utils import find_trajectory_files

    print("\n" + "=" * 60)
    print("DRY RUN — Pipeline Preview")
    print("=" * 60)

    # Data
    traj_files = find_trajectory_files(config.traj_dir, file_pattern=config.file_pattern)
    print(f"\nData:")
    print(f"  Topology:          {config.top}")
    print(f"  Trajectory dir:    {config.traj_dir}")
    print(f"  File pattern:      {config.file_pattern}")
    print(f"  Trajectories found: {len(traj_files)}")
    for f in traj_files[:5]:
        print(f"    {f}")
    if len(traj_files) > 5:
        print(f"    ... and {len(traj_files) - 5} more")

    # Configuration
    print(f"\nConfiguration:")
    print(f"  Preset:            {getattr(args, 'preset', None) or 'custom'}")
    print(f"  Encoder:           {config.encoder_type}")
    print(f"  Selection:         {config.selection}")
    print(f"  Stride:            {config.stride}")
    print(f"  Continuous:        {config.continuous}")
    print(f"  N neighbors:       {config.n_neighbors}")
    print(f"  Epochs:            {config.epochs}")
    print(f"  Device:            {'CPU' if config.cpu else 'CUDA if available'}")
    print(f"  Cache:             {config.cache}")
    print(f"  Hurry mode:        {config.hurry}")

    # Planned experiments
    lag_times = config.lag_times if isinstance(config.lag_times, list) else [config.lag_times]
    n_states_list = config.n_states_list if hasattr(config, 'n_states_list') else [config.n_states]
    total = len(lag_times) * len(n_states_list)

    print(f"\nPlanned experiments ({total} total):")
    print(f"  Lag times:         {lag_times}")
    print(f"  N states:          {n_states_list}")
    for lag in lag_times:
        for ns in n_states_list:
            print(f"    lag{lag:g}ns_{ns}states")

    # State discovery
    discover = getattr(config, 'discover_states', True)
    print(f"\nState discovery:     {'enabled' if discover else 'disabled'}")
    if discover:
        print(f"  Min states:        {getattr(config, 'min_states', 2)}")
        print(f"  Max states:        {getattr(config, 'max_states', 10)}")

    # Phases
    print(f"\nPhases to run:")
    if args.only_analysis:
        print(f"  [skip] Preparation")
        print(f"  [skip] Training")
        print(f"  [ ok ] Analysis")
    else:
        print(f"  [{'skip' if args.skip_preparation else ' ok '}] Preparation")
        print(f"  [{'skip' if args.skip_training else ' ok '}] Training")
        print(f"  [ ok ] Analysis")

    # Output
    print(f"\nOutput directory:    {config.output_dir}")
    if args.resume:
        print(f"  Resuming from:     {args.resume}")

    print(f"\n{'=' * 60}")
    print("No actions taken. Remove --dry_run to execute.")
    print("=" * 60)


def main():
    """Main entry point for pipeline"""
    args = parse_pipeline_args()

    # Validate topology file format early
    validate_topology_file(args.top)

    # Load configuration
    if args.preset:
        print(f"Loading preset: {args.preset}")
        config = get_config(args.preset)
    elif args.model:
        print(f"Using model: {args.model}")
        config = get_config(args.model)
    else:
        print("Using base configuration")
        from pygv.config import BaseConfig
        config = BaseConfig()

    # Override with command-line arguments
    config.traj_dir = args.traj_dir
    config.top = args.top
    config.lag_times = args.lag_times
    config.cache = args.cache
    config.hurry = args.hurry
    config.output_dir = args.output_dir
    config.protein_name = args.protein_name
    config.cpu = args.cpu
    config.exp_name = args.exp_name
    config.resume_training = args.resume_training
    if args.angular_features is not None:
        config.angular_features = args.angular_features
    if args.angular_bins is not None:
        config.angular_bins = args.angular_bins
    if args.save_every is not None:
        config.save_every = args.save_every
    if config.resume_training and int(config.save_every) <= 0:
        raise SystemExit(
            "--resume_training requires --save_every > 0: resume_state.pt is written "
            "on the checkpoint boundary, so with checkpointing off there is nothing "
            "to resume from."
        )

    # n_states: if explicitly provided, use it and skip discovery for state count
    if args.n_states is not None:
        config.n_states_list = args.n_states
        config._n_states_from_cli = True
    else:
        # Will be determined by state discovery; fall back to config default
        config.n_states_list = [config.n_states]

    # State discovery: on by default, disabled with --no_discover_states
    if args.no_discover_states:
        config.discover_states = False
    if args.min_states is not None:
        config.min_states = args.min_states
    if args.max_states is not None:
        config.max_states = args.max_states

    # Override training parameters only if explicitly provided
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.clip_grad is not None:
        config.clip_grad = args.clip_grad
    if args.lr_schedule is not None:
        config.lr_schedule = args.lr_schedule
    if args.lr_min is not None:
        config.lr_min = args.lr_min
    if args.auto_stride:
        config.auto_stride = True
    if args.warm_start_retrains:
        config.warm_start_retrains = True
    if args.no_warm_start_retrains:
        config.warm_start_retrains = False
    if args.max_retrains is not None:
        config.max_retrains = args.max_retrains
    if args.no_convergence_check:
        config.convergence_check = False
    if args.early_stopping_patience is not None:
        config.early_stopping_patience = args.early_stopping_patience
    if args.early_stopping_tol is not None:
        config.early_stopping_tol = args.early_stopping_tol
    if args.early_stopping_min_epochs is not None:
        config.early_stopping_min_epochs = args.early_stopping_min_epochs
    if args.seed is not None:
        config.seed = args.seed
    # Architecture / training overrides (per-experiment reproduction protocols)
    if args.hidden_dim is not None:
        config.hidden_dim = args.hidden_dim
    if args.output_dim is not None:
        config.output_dim = args.output_dim
    if args.n_interactions is not None:
        config.n_interactions = args.n_interactions
    if args.n_neighbors is not None:
        config.n_neighbors = args.n_neighbors
    if args.gaussian_expansion_dim is not None:
        config.gaussian_expansion_dim = args.gaussian_expansion_dim
    # ML3 encoder width/depth (the ML3 path reads ml3_* dims, not the generic ones)
    for _p in ('painn_hidden_dim', 'painn_output_dim', 'painn_n_interactions',
               'painn_activation', 'painn_cutoff'):
        if getattr(args, _p, None) is not None:
            setattr(config, _p, getattr(args, _p))
    if getattr(args, 'painn_shared_interactions', False):
        config.painn_shared_interactions = True
    if getattr(args, 'ml3_node_dim', None) is not None:
        config.ml3_node_dim = args.ml3_node_dim
    if getattr(args, 'ml3_edge_dim', None) is not None:
        config.ml3_edge_dim = args.ml3_edge_dim
    if getattr(args, 'ml3_hidden_dim', None) is not None:
        config.ml3_hidden_dim = args.ml3_hidden_dim
    if getattr(args, 'ml3_output_dim', None) is not None:
        config.ml3_output_dim = args.ml3_output_dim
    if getattr(args, 'ml3_num_layers', None) is not None:
        config.ml3_num_layers = args.ml3_num_layers
    if args.distance_min is not None:
        config.distance_min = args.distance_min
    if args.distance_max is not None:
        config.distance_max = args.distance_max
    if args.gaussian_var is not None:
        if args.gaussian_var <= 0:
            raise ValueError(f"--gaussian_var must be > 0, got {args.gaussian_var}")
        config.gaussian_var = args.gaussian_var
    # The dataset's RBF override path requires *both* bounds; passing only one
    # silently falls back to data-derived for both (vampnet_dataset.py:155).
    # Raise here so the CLI gives a clear error instead of silently ignoring.
    if (config.distance_min is None) != (config.distance_max is None):
        raise ValueError(
            "--distance_min and --distance_max must be set together "
            f"(got distance_min={config.distance_min}, distance_max={config.distance_max})"
        )
    if config.distance_min is not None and config.distance_min >= config.distance_max:
        raise ValueError(
            f"--distance_min ({config.distance_min}) must be < --distance_max "
            f"({config.distance_max})"
        )
    if args.use_attention is not None:
        config.use_attention = args.use_attention
    # Pre-encoder embedding MLP — paired toggle + per-field overrides.
    if args.use_embedding is not None:
        config.use_embedding = args.use_embedding
    if args.embedding_hidden_dim is not None:
        config.embedding_hidden_dim = args.embedding_hidden_dim
    if args.embedding_out_dim is not None:
        config.embedding_out_dim = args.embedding_out_dim
    if args.embedding_num_layers is not None:
        config.embedding_num_layers = args.embedding_num_layers
    if args.embedding_act is not None:
        config.embedding_act = args.embedding_act
    if args.embedding_dropout is not None:
        config.embedding_dropout = args.embedding_dropout
    if args.embedding_norm is not None:
        # Accept the literal "none" string from the CLI as Python None.
        config.embedding_norm = None if args.embedding_norm.lower() == "none" else args.embedding_norm
    # Classifier head overrides.
    if args.clf_hidden_dim is not None:
        config.clf_hidden_dim = args.clf_hidden_dim
    if args.clf_num_layers is not None:
        config.clf_num_layers = args.clf_num_layers
    if args.clf_dropout is not None:
        config.clf_dropout = args.clf_dropout
    if args.clf_activation is not None:
        config.clf_activation = args.clf_activation
    if args.clf_norm is not None:
        config.clf_norm = None if args.clf_norm.lower() == "none" else args.clf_norm
    if args.file_pattern is not None:
        config.file_pattern = args.file_pattern
    if args.lr is not None:
        config.lr = args.lr
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.training_jitter is not None:
        config.training_jitter = args.training_jitter
    if args.init_method is not None:
        config.init_method = args.init_method
    if args.encoder_variant is not None:
        config.encoder_variant = args.encoder_variant
    if args.val_split is not None:
        config.val_split = args.val_split
    if getattr(args, 'split_mode', None) is not None:
        config.split_mode = args.split_mode
    if getattr(args, 'n_blocks', None) is not None:
        config.n_blocks = args.n_blocks
    if getattr(args, 'split_seed', None) is not None:
        config.split_seed = args.split_seed
    if args.stride is not None:
        config.stride = args.stride
    if args.selection is not None:
        config.selection = args.selection
    if args.no_continuous:
        config.continuous = False
    if args.timestep is not None:
        config.timestep = args.timestep
    if getattr(args, 'pymol', None) is not None:
        config.pymol = args.pymol
    if getattr(args, 'kinetics_max_frames', None) is not None:
        config.kinetics_max_frames = args.kinetics_max_frames

    # Reversible training
    if args.reversible:
        config.reversible = True
    # RevGraphVAMP three-phase schedule overrides
    if getattr(args, 'rev_three_phase', False):
        config.rev_three_phase = True
    for _f in ('epoch_chi', 'epoch_us', 'epoch_all',
               'lr_chi', 'lr_us', 'lr_all', 'rev_activation'):
        _v = getattr(args, _f, None)
        if _v is not None:
            setattr(config, _f, _v)
    if getattr(args, 'rev_renorm', False):
        config.rev_renorm = True

    # State diagnostics overrides
    if args.population_threshold is not None:
        config.population_threshold = args.population_threshold
    if args.jsd_threshold is not None:
        config.jsd_threshold = args.jsd_threshold

    # Validate lag times against trajectory timestep before any work begins
    preflight_warnings = []
    if not args.only_analysis:
        validate_lag_times(config, warnings=preflight_warnings)

    # --validate_only: run all validations above, then exit
    if args.validate_only:
        print("\nAll validations passed.")
        return 0

    # --dry_run: preview planned experiments without running anything
    if args.dry_run:
        _print_dry_run_summary(config, args)
        return 0

    # Create orchestrator and run pipeline.
    # Returns the process exit code: setuptools wraps this as sys.exit(main()),
    # and so does the __main__ block below.  Any required-result failure (see
    # pygv.utils.run_warnings) exits 1; the traceback, pipeline_summary.json
    # (status "failed") and the final summary were already written by
    # run_complete_pipeline.
    orchestrator = PipelineOrchestrator(config)
    orchestrator.warnings.extend(preflight_warnings)
    try:
        orchestrator.run_complete_pipeline(
            skip_preparation=args.skip_preparation,
            skip_training=args.skip_training,
            only_analysis=args.only_analysis,
            resume=args.resume,
        )
    except Exception as e:
        print(f"pygvamp: FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
