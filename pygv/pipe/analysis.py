#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VAMPNet Analysis Pipeline

This script provides a command-line interface for analyzing molecular dynamics data
using trained VAMPNet models.
"""
# Import arguments parser
from pygv.args.args_anly import parse_anly_args, parse_config

import os
import sys
import torch
import numpy as np
import mdtraj as md

from pygv.utils.analysis import (calculate_state_edge_attention_maps, generate_state_structures,
                                 save_attention_colored_structures, extract_residue_indices_from_selection)
from pygv.utils.plotting import (plot_transition_probabilities, plot_state_edge_attention_maps,
                                 plot_state_attention_weights, plot_all_residue_attention_directions,
                                 visualize_state_ensemble, visualize_attention_ensemble,
                                 plot_state_network)

from pygv.vampnet.vampnet import VAMPNet
from pygv.vampnet.rev_vampnet import RevVAMPNet
from pygv.utils.analysis import analyze_vampnet_outputs
from torch_geometric.loader import DataLoader
from pygv.dataset.vampnet_dataset import VAMPNetDataset
from pygv.utils.pipe_utils import find_trajectory_files
from pygv.utils.logging_utils import PipelineLogger
from pygv.utils.run_warnings import (record_warning, format_warning_summary,
                                     RequiredResultError)

def get_model_and_traj_directory(args):
    """
    Get paths to the best model and trajectory files, verifying they exist.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments containing model_path, traj_dir, and analysis_dir

    Returns
    -------
    dict
        Dictionary containing verified paths
    """
    paths = {}

    # Verify model path
    model_path = os.path.expanduser(args.model_path)
    if not os.path.isfile(model_path):
        sys.exit(f"Error: Model file not found at {model_path}")
    paths['model_path'] = model_path

    # Verify trajectory directory
    traj_dir = os.path.expanduser(args.traj_dir)
    if not os.path.isdir(traj_dir):
        sys.exit(f"Error: Trajectory directory not found at {traj_dir}")
    paths['traj_dir'] = traj_dir

    # Verify topology file
    top_file = os.path.expanduser(args.top)
    if not os.path.isfile(top_file):
        sys.exit(f"Error: Topology file not found at {top_file}")
    from pygv.pipe.master_pipeline import validate_topology_file
    validate_topology_file(top_file)
    paths['top_file'] = top_file

    # Set analysis directory
    analysis_dir = os.path.expanduser(args.analysis_dir)
    os.makedirs(analysis_dir, exist_ok=True)
    paths['analysis_dir'] = analysis_dir

    return paths


def load_model(model_path, args, device):
    """
    Load a previously saved VAMPNet model.

    Parameters
    ----------
    model_path : str
        Path to the saved model file
    args : argparse.Namespace
        Arguments containing device settings
    device: torch.device
    Returns
    -------
    VAMPNet
        The loaded VAMPNet model on the appropriate device
    """
    # Load the model (works for both VAMPNet and RevVAMPNet via torch.load)
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
        model = model.to(device)
        print(f"Model loaded to {device} (type: {type(model).__name__})")
        return model
    except Exception as e:
        # Required result: nothing downstream is meaningful without the model.
        # Raised (not sys.exit) so the orchestrator records it in
        # pipeline_summary.json before the CLI exits non-zero.
        raise RequiredResultError(f"Error loading model {model_path}: {e}") from e


def require_finite_probs(probs):
    """Refuse to analyse state assignments that contain NaN/inf.

    Every kinetic estimate below (transition matrix, ITS, CK, populations) is a
    function of ``probs``; one NaN row poisons all of them.  Until W1 the model's
    forward pass rewrote NaN to 1e-6, which produced finite-looking garbage
    (PaiNN: VAMP-2 = 1.0) instead of an error.
    """
    arr = np.asarray(probs)
    bad = ~np.isfinite(arr)
    if bad.any():
        n_rows = int(bad.reshape(arr.shape[0], -1).any(axis=1).sum()) if arr.ndim else 1
        raise RequiredResultError(
            f"State assignments contain non-finite values in {n_rows} of "
            f"{arr.shape[0] if arr.ndim else 1} frames; refusing to compute kinetics "
            f"from them (the model produced NaN/inf on these inputs).")

def create_dataset_and_loader(args):
    """Create dataset and data loader"""
    # Getting all trajectories in traj directory
    traj_files = find_trajectory_files(dataset_path=args.traj_dir,
                                       file_pattern=args.file_pattern)

    print("Creating dataset...")
    dataset = VAMPNetDataset(
        trajectory_files=traj_files,
        topology_file=args.top,
        lag_time=args.lag_time,
        n_neighbors=args.n_neighbors,
        node_embedding_dim=args.node_embedding_dim,
        gaussian_expansion_dim=args.gaussian_expansion_dim,
        distance_min=getattr(args, 'distance_min', None),
        distance_max=getattr(args, 'distance_max', None),
        gaussian_var=getattr(args, 'gaussian_var', None),
        selection=args.selection,
        stride=args.stride,
        cache_dir=args.cache_dir,
        use_cache=True if args.cache_dir is not None else False,
        timestep=getattr(args, 'timestep', None),
        continuous=getattr(args, 'continuous', True),
        angular_features=getattr(args, 'angular_features', 'none'),
        angular_bins=getattr(args, 'angular_bins', 8),
    )

    # Get frames dataset instead of time-lagged pairs dataset
    frames_dataset = dataset.get_frames_dataset(return_pairs=False)

    # Attention / embedding / structure pass: capped, as contiguous blocks.
    # Kinetics use their own (by default uncapped) pass: create_kinetics_loader.
    _, max_lag_frames = kinetic_lag_frames(dataset, args)
    frames_dataset, segment_lengths = select_analysis_frames(
        dataset, frames_dataset,
        max_frames=getattr(args, 'analysis_max_frames', 50_000),
        max_lag_frames=max_lag_frames,
    )

    print(f"Dataset created with {len(frames_dataset)} frames for analysis")

    # Create data loader
    loader = DataLoader(
        frames_dataset,
        shuffle=False, # Always false for inference
        batch_size=args.batch_size if hasattr(args, 'batch_size') else 32,
        pin_memory=torch.cuda.is_available() and not args.cpu
    )

    return dataset, loader, segment_lengths


def select_analysis_frames(dataset, frames_dataset, max_frames, max_lag_frames, seed=42):
    """Pick the frames to run analysis inference on, keeping them time-contiguous.

    Returns the (possibly subsetted) frames dataset and the lengths of its
    contiguous runs. Kinetic estimators (transition matrix, ITS, CK) must be
    given these lengths so they never pair frames across a run boundary.
    Shared by the analysis phase and the post-training analysis in
    training.py, so both subsample the same frames.
    """
    from pygv.utils.segments import (trajectory_segments, block_frames_for_lag,
                                     contiguous_block_subsample)

    n_frames = len(frames_dataset)
    segments = trajectory_segments(
        n_frames,
        getattr(dataset, 'trajectory_boundaries', None),
        getattr(dataset, 'continuous', True),
    )
    block = block_frames_for_lag(max_lag_frames)
    indices, segment_lengths = contiguous_block_subsample(segments, max_frames, block, seed=seed)

    if len(indices) < n_frames:
        print(f"Subsampling {n_frames} → {len(indices)} frames for analysis as "
              f"{len(segment_lengths)} contiguous blocks (block length {block} frames, "
              f"longest kinetic lag {max_lag_frames} frames)")
        frames_dataset = torch.utils.data.Subset(frames_dataset, indices)
    if len(segments) > 1:
        print(f"Kinetics restricted to {len(segment_lengths)} contiguous segments "
              f"(non-continuous mode: no transitions across trajectory boundaries)")
    usable = sum(n for n in segment_lengths if n > max_lag_frames)
    if usable == 0:
        print(f"WARNING: no contiguous segment is longer than {max_lag_frames} frames; "
              f"long-lag ITS/CK points will be NaN")
    return frames_dataset, segment_lengths


def kinetic_lag_frames(dataset, args):
    """Analysis lag in frames, and the longest lag the kinetic estimators use.

    ITS goes to 5x lag, the CK test (lags 0.5/1/2 x lag, 5 steps) to
    2 x lag x 4 = 8x lag.
    """
    timestep_ns = dataset._infer_timestep(timestep_override_ns=getattr(args, 'timestep', None)) / 1000
    lag_frames = max(1, int(round(args.lag_time / (timestep_ns * args.stride))))
    return lag_frames, 8 * lag_frames


def create_kinetics_loader(dataset, args):
    """Loader over the frames the kinetics are computed from.

    Transition matrix, ITS, CK and the state diagnostics only need state
    probabilities, which are cheap to compute for every frame. So unlike the
    attention/embedding pass (capped at ``analysis_max_frames``), kinetics use
    all frames by default; ``kinetics_max_frames`` caps them (as contiguous
    blocks) for datasets too large to run inference over in reasonable time.

    Returns (loader, segment_lengths); the loader yields frames in time order.
    """
    from pygv.utils.pipe_utils import available_cpus
    frames_dataset = dataset.get_frames_dataset(return_pairs=False)
    cap = getattr(args, 'kinetics_max_frames', None)
    _, max_lag_frames = kinetic_lag_frames(dataset, args)
    frames_dataset, segment_lengths = select_analysis_frames(
        dataset, frames_dataset,
        max_frames=int(cap) if cap else len(frames_dataset),
        max_lag_frames=max_lag_frames,
    )
    n_workers = max(0, min(available_cpus(), 8) - 1)
    loader = DataLoader(
        frames_dataset,
        shuffle=False,
        batch_size=getattr(args, 'batch_size', None) or 32,
        num_workers=n_workers,
        pin_memory=torch.cuda.is_available() and not args.cpu,
    )
    return loader, segment_lengths


def analyze_trajectories(model, paths, args):
    """
    Analyze molecular dynamics trajectories using a trained VAMPNet model.

    Parameters
    ----------
    model : VAMPNet
        The trained VAMPNet model
    paths : dict
        Dictionary containing file paths
    args : argparse.Namespace
        Command line arguments

    Returns
    -------
    dict
        Results of the analysis
    """
    print("\nAnalyzing trajectories...")
    print(f"Using trajectory data from: {paths['traj_dir']}")

    # Set model to evaluation mode
    model.eval()

    # Here you would implement your trajectory analysis code
    # For now, we just return a placeholder result
    results = {
        "model": model,
        "paths": paths,
        "args": args
    }

    print("Analysis complete!")
    return results


def run_analysis(args=None):
    """
    Main function to run the analysis pipeline.

    Pipeline flow:
    1.  Load model, create dataset
    2.  Inference → probs, embeddings, attentions, edge_indices
    3.  Plot transition matrix (original)
    4.  Run state diagnostics → StateReductionReport
    5.  If retrain recommended: report effective_n_states for automatic retraining
    6.  Save diagnostic report (JSON + plots)
    7.  Calculate attention maps (using final probs)
    8.  Plot attention maps
    9.  Generate state structures
    10. PyMOL visualizations
    11. State network plot
    12. ITS analysis
    13. CK test
    14. Interactive report

    Parameters
    ----------
    args : argparse.Namespace, optional
        Command line arguments. If None, they will be parsed from sys.argv.
    """
    # Parse arguments if not provided
    if args is None:
        args = parse_anly_args()

    # Optional-output failures (plots, PyMOL, interactive report) are collected
    # here and returned in results['warnings']; required results (transition
    # matrix, diagnostics, state structures, ITS, CK) raise.
    run_warnings = getattr(args, 'run_warnings', None)
    if run_warnings is None:
        run_warnings = []

    # Get paths to model and trajectory files
    paths = get_model_and_traj_directory(args)

    # Load the model and get device
    if args.cpu is True:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(paths['model_path'], args, device)

    # Print model information
    print(f"\nLoaded model: {type(model).__name__}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    # Print model structure overview
    print("\nModel component overview:")
    if hasattr(model, 'embedding_module'):
        embedding = model.embedding_module if hasattr(model, 'embedding_module') else model.classifier
        print(f"Embedding type: {type(embedding).__name__}")
    if hasattr(model, 'encoder'):
        print(f"Encoder type: {type(model.encoder).__name__}")
    if hasattr(model, 'classifier') or hasattr(model, 'classifier_module'):
        classifier = model.classifier_module if hasattr(model, 'classifier_module') else model.classifier
        print(f"Classifier type: {type(classifier).__name__}")

    # ---- Step 1-2: Create dataset, run inference ----
    dataset, loader, segment_lengths = create_dataset_and_loader(args)

    probs, embeddings, attentions, edge_indices = analyze_vampnet_outputs(
        model=model,
        data_loader=loader,
        save_folder=paths['analysis_dir'],
        batch_size=args.batch_size if hasattr(args, 'batch_size') else 32,
        device=device,
        return_tensors=False
    )

    require_finite_probs(probs)

    from pygv.utils.segments import save_segment_lengths, save_kinetics_probs
    save_segment_lengths(paths['analysis_dir'], segment_lengths)

    # ---- Step 2b: kinetics pass (probabilities only, all frames) ----
    # The pass above is capped for attention/embeddings. Kinetics from a few
    # dozen blocks are noisy for rare states (a state seen in one block gives
    # a non-physical Koopman eigenvalue > 1), so they get their own pass.
    kin_loader, kin_segments = create_kinetics_loader(dataset, args)
    if sum(kin_segments) == len(probs) and list(kin_segments) == list(segment_lengths):
        kin_probs = probs  # the capped pass already covered every frame
    else:
        from pygv.utils.analysis import infer_state_probs
        print(f"\nKinetics inference on {sum(kin_segments)} frames "
              f"({len(kin_segments)} contiguous segments)...")
        kin_probs = infer_state_probs(model, kin_loader, device)
        require_finite_probs(kin_probs)
    del kin_loader
    save_kinetics_probs(paths['analysis_dir'], kin_probs, kin_segments)

    timestep_override = getattr(args, 'timestep', None)
    inferred_timestep = dataset._infer_timestep(timestep_override_ns=timestep_override) / 1000  # Timestep in nanoseconds

    # ---- Step 3: Plot original transition matrix ----
    from pygv.utils.analysis import calculate_transition_matrices
    is_reversible = isinstance(model, RevVAMPNet)

    if is_reversible:
        from pygv.utils.analysis import extract_learned_transition_matrix
        learned_K, learned_pi = extract_learned_transition_matrix(model)
        original_transition_matrix = learned_K

        # Also compute count-based estimate for comparison
        count_based_K, _ = calculate_transition_matrices(
            probs=kin_probs, lag_time=args.lag_time, stride=args.stride, timestep=inferred_timestep,
            segment_lengths=kin_segments,
        )

        # Save both matrices
        np.save(os.path.join(paths['analysis_dir'], f"{args.protein_name}_learned_K.npy"), learned_K)
        np.save(os.path.join(paths['analysis_dir'], f"{args.protein_name}_learned_pi.npy"), learned_pi)
        np.save(os.path.join(paths['analysis_dir'], f"{args.protein_name}_count_based_K.npy"), count_based_K)

        print(f"Learned stationary distribution: {learned_pi}")
        print(f"Max |learned_K - count_K|: {np.max(np.abs(learned_K - count_based_K)):.6f}")
    else:
        original_transition_matrix, _ = calculate_transition_matrices(
            probs=kin_probs,
            lag_time=args.lag_time,
            stride=args.stride,
            timestep=inferred_timestep,
            segment_lengths=kin_segments,
        )

    plot_transition_probabilities(
        probs=kin_probs,
        save_dir=paths['analysis_dir'],
        protein_name=args.protein_name,
        lag_time=args.lag_time,
        stride=args.stride,
        timestep=inferred_timestep,
        segment_lengths=kin_segments,
    )

    # ---- Step 4-6: State diagnostics ----
    population_threshold = getattr(args, 'population_threshold', 0.02)
    jsd_threshold = getattr(args, 'jsd_threshold', 0.05)

    from pygv.utils.state_diagnostics import recommend_state_reduction
    from pygv.utils.state_merging import save_merge_report
    from pygv.utils.plotting import (plot_eigenvalue_spectrum, plot_jsd_heatmap,
                                      plot_diagnostic_summary)

    print("\n" + "=" * 60)
    print("STATE QUALITY DIAGNOSTICS")
    print("=" * 60)

    diagnostic_report = recommend_state_reduction(
        transition_matrix=original_transition_matrix,
        probs=kin_probs,
        population_threshold=population_threshold,
        jsd_threshold=jsd_threshold,
    )
    print(diagnostic_report.summary())

    final_probs = probs

    if diagnostic_report.recommendation == "retrain":
        print(f"\nRecommendation: RETRAIN with ~{diagnostic_report.effective_n_states} states "
              f"(reduction from {diagnostic_report.original_n_states}).")
    else:
        print("\nNo state reduction needed.")

    # Save diagnostic report
    report_path = save_merge_report(
        report=diagnostic_report,
        merge_result=None,
        save_dir=paths['analysis_dir'],
        protein_name=args.protein_name,
    )
    print(f"Diagnostic report saved to: {report_path}")

    # Plot diagnostics
    try:
        plot_eigenvalue_spectrum(
            eigenvalues=diagnostic_report.eigenvalues,
            gap_ratios=diagnostic_report.gap_ratios,
            suggested_n_states=diagnostic_report.eigenvalue_gap_suggestion,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
        )
        plot_jsd_heatmap(
            jsd_matrix=diagnostic_report.jsd_matrix,
            merge_groups=diagnostic_report.merge_groups,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
        )
        plot_diagnostic_summary(
            diagnostic_report=diagnostic_report,
            original_transition_matrix=original_transition_matrix,
            merge_result=None,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
        )
        print("Diagnostic plots saved.")
    except Exception as e:
        # Optional output: the diagnostic itself (verdict, eigenvalues, JSD) is
        # already in the saved report above; only the PNGs are missing.
        record_warning(run_warnings, 'diagnostic_plots', e)

    # ---- Step 7-8: Attention maps (using final_probs) ----
    topology = md.load(args.top).topology
    residue_indices, residue_names = extract_residue_indices_from_selection(
        selection_string=args.selection,
        topology=topology
    )

    state_attention_maps, state_populations = calculate_state_edge_attention_maps(
        edge_attentions=attentions,
        edge_indices=edge_indices,
        probs=final_probs,
        save_dir=paths['analysis_dir'],
        protein_name=args.protein_name,
    )

    # Equivariant encoders (PaiNN) have no attention mechanism, so
    # calculate_state_edge_attention_maps returns None. That is legitimate, not a
    # failure — skip the attention artifacts loudly and let the rest of the
    # analysis (ITS/CK, transition matrices, state structures) proceed. Before this
    # guard, a PaiNN run raised here, Phase 3 swallowed it, and the job exited 0
    # with analysis_completed: [] — producing nothing at all.
    has_attention = state_attention_maps is not None
    if has_attention:
        plot_state_edge_attention_maps(
            state_attention_maps=state_attention_maps,
            state_populations=state_populations,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            threshold=0.001,
            residue_indices=residue_indices
        )

        plot_state_attention_weights(
            state_attention_maps=state_attention_maps,
            topology_file=args.top,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            plot_sum_direction="target",
            atom_selection=args.selection,
        )
        print("Attention analysis complete")
    else:
        print("SKIPPED: attention artifacts (maps, weights, residue directions, "
              "attention-coloured structures) — this encoder exposes no attention. "
              "ITS/CK, transition matrices, populations and state structures are "
              "unaffected.")

    # ---- Step 9: Generate state structures ----
    # Use full-protein visualization topology if available (for cartoon rendering)
    viz_topology = getattr(args, 'viz_topology', None)
    viz_selection = "protein" if viz_topology else args.selection

    print("Generating state structures")
    state_structures = generate_state_structures(
        traj_folder=args.traj_dir,
        topology_file=args.top,
        probs=final_probs,
        save_dir=paths['analysis_dir'],
        protein_name=args.protein_name,
        stride=args.stride,
        n_structures=10,
        prob_threshold=0.0,
        selection=viz_selection,
        file_pattern=args.file_pattern,
    )

    # ---- Step 10: PyMOL visualizations (optional) ----
    try:
        visualize_state_ensemble(
            state_structures=state_structures,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            image_size=(800, 600),
            pymol_executable=getattr(args, 'pymol', None),
        )
        print("Representative state structures generated")
    except Exception as e:
        record_warning(run_warnings, 'pymol_state_ensemble', e)

    if has_attention:
        save_attention_colored_structures(
            state_structures=state_structures,
            state_attention_maps=state_attention_maps,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            residue_indices=residue_indices,
            residue_names=residue_names
        )

        try:
            visualize_attention_ensemble(
                state_structures=state_structures,
                state_attention_maps=state_attention_maps,
                save_dir=paths['analysis_dir'],
                protein_name=args.protein_name,
            )
            print("Attention-colored visualizations generated")
        except Exception as e:
            record_warning(run_warnings, 'pymol_attention_ensemble', e)

    # ---- Step 11: State network plot ----
    plot_state_network(
        probs=kin_probs,
        state_structures=state_structures,
        save_dir=paths['analysis_dir'],
        protein_name=args.protein_name,
        lag_time=args.lag_time,
        stride=args.stride,
        timestep=inferred_timestep,
        segment_lengths=kin_segments,
    )
    print("State network plotted")

    # ---- Step 12: ITS analysis (required result) ----
    try:
        from pygv.utils.its import analyze_implied_timescales
        # Generate lag times: 10 points from timestep*stride to 5*lag_time
        # Grid in whole frames: a non-integer frame lag would be rounded by
        # get_its, and a lag below one frame would round to 0 (identity Koopman).
        effective_timestep = inferred_timestep * args.stride
        max_lag = min(5 * args.lag_time, (max(kin_segments) * effective_timestep) / 3)
        max_lag_frames = max(1, int(max_lag / effective_timestep))
        its_lag_frames = np.unique(np.round(np.linspace(1, max_lag_frames, 10)).astype(int))
        its_lag_times = (its_lag_frames * effective_timestep).tolist()

        print("\nRunning implied timescales analysis...")
        analyze_implied_timescales(
            probs=kin_probs,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            lag_times_ns=its_lag_times,
            stride=args.stride,
            timestep=inferred_timestep,
            segment_lengths=kin_segments,
        )
    except Exception as e:
        raise RequiredResultError(f"ITS analysis failed: {type(e).__name__}: {e}") from e

    # ---- Step 13: Chapman-Kolmogorov test (required result) ----
    try:
        from pygv.utils.ck import run_ck_analysis
        # Drop multiples that are shorter than one frame (lag 0 is meaningless).
        ck_step = inferred_timestep * args.stride
        ck_lag_times = [args.lag_time * m for m in [0.5, 1.0, 2.0]
                        if round(args.lag_time * m / ck_step) >= 1]

        print("\nRunning Chapman-Kolmogorov test...")
        run_ck_analysis(
            probs=kin_probs,
            save_dir=paths['analysis_dir'],
            protein_name=args.protein_name,
            lag_times_ns=ck_lag_times,
            stride=args.stride,
            timestep=inferred_timestep,
            segment_lengths=kin_segments,
        )
    except Exception as e:
        raise RequiredResultError(f"CK test failed: {type(e).__name__}: {e}") from e

    # ---- Step 14: Interactive report ----
    experiment_dir = os.path.dirname(os.path.dirname(paths['analysis_dir']))
    analysis_parent = os.path.join(experiment_dir, 'analysis')
    if os.path.isdir(analysis_parent):
        from pygv.utils.interactive_report import generate_merged_interactive_report
        print("\nGenerating merged interactive report...")
        try:
            report_path = generate_merged_interactive_report(
                experiment_dir=experiment_dir,
                topology_file=viz_topology or args.top,
                protein_name=args.protein_name,
                max_frames=5000,
                stride=args.stride,
                timestep=inferred_timestep,
                traj_dir=args.traj_dir,
                file_pattern=args.file_pattern,
                selection=viz_selection,
                training_selection=args.selection,
            )
            if report_path:
                print(f"Merged interactive report: {report_path}")
        except Exception as e:
            record_warning(run_warnings, 'interactive_report', e)

    # Build results dict
    results = {
        "model": model,
        "paths": paths,
        "args": args,
        "probs": final_probs,
        "original_probs": probs,
        "kinetics_probs": kin_probs,
        "kinetics_segment_lengths": kin_segments,
        "embeddings": embeddings,
        "diagnostic_report": diagnostic_report,
        "state_attention_maps": state_attention_maps,
        "state_populations": state_populations,
        "is_reversible": is_reversible,
        "warnings": run_warnings,
    }

    print(f"\nResults saved to: {paths['analysis_dir']}")

    return results


if __name__ == "__main__":
    # Get args
    args = parse_anly_args()

    # Start logging to analysis directory
    log_dir = os.path.join(os.path.expanduser(args.analysis_dir), "logs")
    with PipelineLogger(log_dir=log_dir):
        # Run the analysis pipeline.  Required-result failures raise (non-zero
        # exit); optional-output failures are listed here.
        results = run_analysis(args=args)
        summary = format_warning_summary(results.get('warnings'))
        if summary:
            print("\n" + summary)
