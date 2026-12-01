#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VAMPNet Training Pipeline

This script provides a command-line interface for training VAMPNet models
on molecular dynamics data.
"""

# Import arguments parser
from pygv.args import parse_train_args


import json
import os
import torch
import numpy as np
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from datetime import datetime

from pygv.dataset.vampnet_dataset import VAMPNetDataset
from pygv.utils.pipe_utils import find_trajectory_files, available_cpus
from pygv.utils.analysis import analyze_vampnet_outputs
from pygv.utils.ck import run_ck_analysis
from pygv.utils.its import analyze_implied_timescales
from pygv.utils.nn_utils import init_for_vamp

from pygv.vampnet import VAMPNet
from pygv.vampnet.rev_vampnet import RevVAMPNet
from pygv.encoder.schnet import SchNetEncoderNoEmbed
from pygv.encoder.schnet_v2 import SchNetEncoderNoEmbedV2
from pygv.encoder.meta_att import Meta
from pygv.encoder.gin import GINEncoder
from pygv.encoder.ml3 import ML3Encoder
from pygv.encoder.painn import PaiNNEncoder

from pygv.scores.vamp_score_v0 import VAMPScore
from pygv.scores.reversible_score import ReversibleVAMPScore
from pygv.classifier.SoftmaxMLP import SoftmaxMLP
from pygv.utils.logging_utils import PipelineLogger

from torch_geometric.nn.models import MLP


def setup_output_directory(args):
    """Setup output directory and return paths"""
    # Create run name if not provided
    if args.run_name is None:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create output directory
    run_dir = os.path.join(args.output_dir, args.run_name)
    model_dir = os.path.join(run_dir, "models")
    plot_dir = os.path.join(run_dir, "plots")

    for directory in [run_dir, model_dir, plot_dir]:
        os.makedirs(directory, exist_ok=True)

    # Create paths
    paths = {
        'run_dir': run_dir,
        'model_dir': model_dir,
        'plot_dir': plot_dir,
        'config': os.path.join(run_dir, 'config.txt'),
        'scores_plot': os.path.join(plot_dir, 'vamp_scores.png'),
        'best_model': os.path.join(model_dir, 'best_model.pt'),
        'final_model': os.path.join(model_dir, 'final_model.pt'),
    }

    return paths


TRAINING_MARKER = 'training_complete.json'


def write_training_marker(paths, args, scores):
    """Record that a training run finished, and how much of it actually ran.

    Resume correctness depends on this file: ``best_model.pt`` is saved on every
    validation improvement starting at epoch 1, so a run killed at epoch 61/100
    leaves one behind that is indistinguishable from a finished run. Only this
    marker, written after the epoch loop returns, distinguishes them.

    ``epochs_run`` may legitimately be less than ``epochs_requested`` when early
    stopping fires; ``early_stopped`` records which case it was so the resume
    check does not mistake a converged run for an interrupted one.
    """
    history = scores if isinstance(scores, dict) else {}
    epochs_requested = int(getattr(args, 'epochs', 0) or 0)
    epochs_run = int(history.get('epochs_run') or epochs_requested)
    marker = {
        'epochs_run': epochs_run,
        'epochs_requested': epochs_requested,
        'early_stopped': epochs_run < epochs_requested,
        'best_score': history.get('best_score'),
        'best_epoch': history.get('best_epoch'),
        # Skipped non-finite batches (below the abort threshold); see nan_guard.py
        'nan_batches': history.get('nan_batches'),
        'lag_time': getattr(args, 'lag_time', None),
        'n_states': getattr(args, 'n_states', None),
        'completed_at': datetime.now().isoformat(),
    }
    marker_path = os.path.join(paths['model_dir'], TRAINING_MARKER)
    tmp = marker_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(marker, f, indent=2)
    os.replace(tmp, marker_path)
    print(f"Training marker written: {marker_path} "
          f"(epochs_run={epochs_run}/{epochs_requested})")
    return marker_path


def save_config(args, paths):
    """Save configuration to a text file"""
    with open(paths['config'], 'w') as f:
        f.write("# Configuration\n\n")

        # Convert args to a dictionary
        args_dict = vars(args)

        # Write each key-value pair
        for key, value in sorted(args_dict.items()):
            f.write(f"{key} = {value}\n")


def build_its_lag_grid(max_tau_ns, frame_ns, max_points=200):
    """Lag times (ns) for the post-training implied-timescale scan.

    The grid is built in frames of the analysed trajectory (``frame_ns`` = raw
    timestep x stride) and converted to ns, so every lag is a whole number of
    frames >= 1 and no two lags map to the same frame count. Lags run up to
    ``max_tau_ns`` with an even frame step chosen to give at most ``max_points``
    values. When a single frame already exceeds ``max_tau_ns`` the grid is one
    frame, the shortest lag the data can express.

    Parameters
    ----------
    max_tau_ns : float
        Longest lag to scan, in ns.
    frame_ns : float
        Time between consecutive analysed frames, in ns.
    max_points : int
        Upper bound on the number of lags.

    Returns
    -------
    list of float
        Lag times in ns, each an exact multiple of ``frame_ns``.
    """
    if not frame_ns or frame_ns <= 0:
        raise ValueError(f"frame_ns must be positive, got {frame_ns}")
    # Small tolerance so max_tau that is an exact multiple of frame_ns survives
    # float division (250 / 2.5 must be 100, not 99).
    max_frames = int(np.floor(max_tau_ns / frame_ns + 1e-9))
    if max_frames < 1:
        print(f"Warning: max_tau={max_tau_ns} ns is shorter than one analysed frame "
              f"({frame_ns} ns); ITS is computed at a single lag of 1 frame.")
        max_frames = 1
    step = max(1, int(np.ceil(max_frames / max_points)))
    lag_frames = range(1, max_frames + 1, step)
    # Rounded to 1e-9 ns only to keep labels clean (0.6, not 0.6000000000000001);
    # far below any frame spacing, so lag_ns / frame_ns still rounds to k.
    return [round(k * frame_ns, 9) for k in lag_frames]


def create_dataset_and_loader(args,
                              is_frame_loader=False,
                              test_split: float = 0.2,
                              seed: int = 42):
    """
    Create dataset and data loaders for training and testing.

    Parameters
    ----------
    args : Namespace
        Arguments containing dataset and loader configurations.  If ``args.seed``
        is set, it overrides the ``seed`` kwarg here (so multi-seed sweeps get
        distinct train/val splits and torch RNG state per run).
    is_frame_loader : bool, default=False
        Whether to create a frame-wise dataset loader (for inference).
    test_split : float, default=0.2
        Fraction of the dataset to use for testing.
    seed : int, default=42
        Random seed for reproducibility.  Overridden by ``args.seed`` when set.

    Returns
    -------
    tuple
        (dataset, train_dataset, train_loader, test_dataset, test_loader)
    """
    # Seed override — when present on args, it wins (multi-seed sweeps).
    args_seed = getattr(args, 'seed', None)
    if args_seed is not None:
        seed = int(args_seed)

    # Getting all trajectories in traj directory
    traj_files = find_trajectory_files(args.traj_dir, file_pattern=args.file_pattern)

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
        use_cache=args.use_cache,
        timestep=getattr(args, 'timestep', None),
        continuous=getattr(args, 'continuous', True),
        angular_features=getattr(args, 'angular_features', 'none'),
        angular_bins=getattr(args, 'angular_bins', 8),
        runtime_stride=getattr(args, 'runtime_stride', 1),
        seed=seed,
    )

    print(f"Dataset created with {len(dataset)} samples")

    # Split dataset into training and testing sets
    test_size = int(len(dataset) * test_split)
    train_size = len(dataset) - test_size

    split_mode = getattr(args, 'split_mode', 'random') or 'random'
    if split_mode == 'blocked':
        # Temporally blocked (honest) split — whole contiguous frame blocks go to
        # train or val, with a lag-width seam buffer. See pygv/dataset/splits.py.
        from pygv.dataset.splits import make_blocked_split
        split_seed = getattr(args, 'split_seed', None)
        split_seed = int(split_seed) if split_seed is not None else seed
        n_blocks = getattr(args, 'n_blocks', 10) or 10
        tr_idx, va_idx, n_dropped = make_blocked_split(
            dataset.t0_indices, dataset.t1_indices, dataset.n_frames,
            val_frac=test_split, n_blocks=n_blocks, seed=split_seed,
            trajectory_boundaries=getattr(dataset, 'trajectory_boundaries', None),
        )
        train_dataset = Subset(dataset, tr_idx.tolist())
        test_dataset = Subset(dataset, va_idx.tolist())
        print(f"Blocked split (n_blocks={n_blocks}, seed={split_seed}): "
              f"{len(train_dataset)} train / {len(test_dataset)} val pairs, "
              f"{n_dropped} dropped at seams")
    else:
        # Random/interleaved split (default — unchanged behavior).
        generator = torch.Generator().manual_seed(seed)
        train_dataset, test_dataset = random_split(
            dataset, [train_size, test_size], generator=generator)

    print(f"Training set: {len(train_dataset)} samples")
    print(f"Testing set: {len(test_dataset)} samples")

    # If individual frames are needed (for the tests), return a framewise dataset
    if is_frame_loader:
        # Get frames dataset instead of time-lagged pairs dataset
        frames_dataset = dataset.get_frames_dataset(return_pairs=False)

        # Subsample for analysis if the dataset is very large — without this,
        # the post-training analysis block builds a loader over the entire
        # dataset and OOM-killed NTL9 v2 (14.7M frames) after training.
        # Subsampled as time-contiguous blocks (pygv.utils.segments) so the
        # CK/ITS lags below are calibrated; the run lengths travel on the
        # loader as `segment_lengths`. Longest lag needed: CK runs 10 steps
        # at lag (9x lag), ITS goes to max_tau ns.
        from pygv.pipe.analysis import select_analysis_frames
        timestep_ns = dataset._infer_timestep(timestep_override_ns=getattr(args, 'timestep', None)) / 1000
        frame_ns = timestep_ns * args.stride
        max_lag_ns = max(9 * args.lag_time, getattr(args, 'max_tau', None) or 250)
        frames_dataset, segment_lengths = select_analysis_frames(
            dataset, frames_dataset,
            max_frames=getattr(args, 'analysis_max_frames', 50_000),
            max_lag_frames=max(1, int(round(max_lag_ns / frame_ns))),
        )

        train_loader = DataLoader(
            frames_dataset,
            shuffle=False,  # Always false for inference
            batch_size=args.batch_size,
            pin_memory=torch.cuda.is_available() and not args.cpu
        )
        test_loader = None  # Frame loader is typically used for inference only
        train_loader.segment_lengths = segment_lengths  # contiguous runs, for CK/ITS
    else:
        # Create data loaders for training and testing
        # drop_last=True avoids single-sample batches that crash BatchNorm.
        #
        # Worker split: the training loader is the hot path, so it gets all
        # available CPUs.  The test loader only runs at epoch end and at
        # sample_validate_every batches; a single non-persistent worker is
        # enough — making it persistent would idle a CPU slot during the
        # training loop just to hold worker state.
        n_train_workers = max(1, available_cpus())
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            batch_size=args.batch_size,
            drop_last=True,
            pin_memory=torch.cuda.is_available() and not args.cpu,
            num_workers=n_train_workers,
            persistent_workers=True,
            prefetch_factor=4,
        )
        test_loader = DataLoader(
            test_dataset,
            shuffle=True,
            batch_size=args.batch_size,
            drop_last=True,
            pin_memory=torch.cuda.is_available() and not args.cpu,
            num_workers=1,
            persistent_workers=False,
            prefetch_factor=2,
        )

    return dataset, train_dataset, train_loader, test_dataset, test_loader


def create_model(args):
    """Create VAMPNet model"""
    # Create encoder based on selected type
    if args.encoder_type.lower() == 'schnet':
        encoder_cls = (SchNetEncoderNoEmbedV2
                       if getattr(args, 'encoder_variant', 'v1') == 'v2'
                       else SchNetEncoderNoEmbed)
        encoder = encoder_cls(
            node_dim=args.node_dim,
            edge_dim=args.edge_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            n_interactions=args.n_interactions,
            activation=args.activation,
            use_attention=args.use_attention,
            edge_norm_eps=args.edge_norm_eps
        )
    elif args.encoder_type.lower() == 'meta':
        encoder = Meta(
            node_dim=args.meta_node_dim,
            edge_dim=args.meta_edge_dim,
            global_dim=args.meta_global_dim,
            num_node_mlp_layers=args.meta_num_node_mlp_layers,
            num_edge_mlp_layers=args.meta_num_edge_mlp_layers,
            num_global_mlp_layers=args.meta_num_global_mlp_layers,
            hidden_dim=args.meta_hidden_dim,
            output_dim=args.meta_output_dim,
            num_meta_layers=args.meta_num_meta_layers,
            embedding_type=args.meta_embedding_type,
            act=args.meta_activation,
            norm=args.meta_norm,
            dropout=args.meta_dropout
        )
    elif args.encoder_type.lower() == 'gin':
        encoder = GINEncoder(
            node_dim=args.node_dim,
            edge_dim=args.edge_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            n_interactions=args.n_interactions,
            activation=args.activation,
            use_attention=args.use_attention,
            edge_norm_eps=args.edge_norm_eps
        )
    elif args.encoder_type.lower() == 'ml3':
        encoder = ML3Encoder(
            node_dim=args.ml3_node_dim,
            edge_dim=args.ml3_edge_dim,
            hidden_dim=args.ml3_hidden_dim,
            output_dim=args.ml3_output_dim,
            num_layers=args.ml3_num_layers,
            activation=args.ml3_activation,
            use_attention=args.ml3_use_attention,
            edge_mode=args.ml3_edge_mode,
            nfreq=args.ml3_nfreq,
            spectral_dv=args.ml3_spectral_dv,
            recfield=args.ml3_recfield,
            nout1=args.ml3_nout1,
            nout2=args.ml3_nout2,
        )
    elif args.encoder_type.lower() == 'painn':
        encoder = PaiNNEncoder(
            node_dim=args.node_dim,
            edge_dim=args.edge_dim,
            hidden_dim=args.painn_hidden_dim or args.hidden_dim,
            output_dim=args.painn_output_dim or args.output_dim,
            n_interactions=args.painn_n_interactions or args.n_interactions,
            activation=args.painn_activation,
            cutoff=args.painn_cutoff,
            shared_interactions=args.painn_shared_interactions,
        )
    else:
        raise ValueError(f"Unsupported encoder type: {args.encoder_type}. "
                         f"Choose from 'schnet', 'meta', 'gin', 'ml3', or 'painn'.")

    # Get output dimension based on encoder type
    if args.encoder_type.lower() in ('schnet', 'gin'):
        output_dim = args.output_dim
    elif args.encoder_type.lower() == 'meta':
        output_dim = args.meta_output_dim
    elif args.encoder_type.lower() == 'ml3':
        output_dim = args.ml3_output_dim
    elif args.encoder_type.lower() == 'painn':
        output_dim = args.painn_output_dim or args.output_dim

    # Create VAMP score module
    vamp_score = VAMPScore(epsilon=args.vamp_epsilon, mode='regularize')

    # Create classifier if requested
    classifier = None
    if args.n_states > 0:
        if args.encoder_type in ('schnet', 'gin', 'painn'):
            classifier = SoftmaxMLP(
                in_channels=args.output_dim,
                hidden_channels=args.clf_hidden_dim,
                out_channels=args.n_states,
                num_layers=args.clf_num_layers,
                dropout=args.clf_dropout,
                act=args.clf_activation,
                norm=args.clf_norm
            )
        elif args.encoder_type == 'meta':
            classifier = SoftmaxMLP(
                in_channels=args.meta_output_dim,
                hidden_channels=args.clf_hidden_dim,
                out_channels=args.n_states,
                num_layers=args.clf_num_layers,
                dropout=args.clf_dropout,
                act=args.clf_activation,
                norm=args.clf_norm
            )
        elif args.encoder_type == 'ml3':
            classifier = SoftmaxMLP(
                in_channels=args.ml3_output_dim,
                hidden_channels=args.clf_hidden_dim,
                out_channels=args.n_states,
                num_layers=args.clf_num_layers,
                dropout=args.clf_dropout,
                act=args.clf_activation,
                norm=args.clf_norm
            )

    if args.use_embedding:
        # Create an embedding module
        embedding_module = MLP(
                    in_channels=args.embedding_in_dim,
                    hidden_channels=args.embedding_hidden_dim,
                    out_channels=args.embedding_out_dim,
                    num_layers=args.embedding_num_layers,
                    dropout=args.embedding_dropout,
                    act=args.embedding_act,
                    norm=args.embedding_norm
                )
    else:
        embedding_module = None

    # Create model (RevVAMPNet or standard VAMPNet)
    if getattr(args, 'reversible', False):
        rev_score = ReversibleVAMPScore(
            n_states=args.n_states,
            epsilon=args.vamp_epsilon
        )
        model = RevVAMPNet(
            embedding_module=embedding_module,
            encoder=encoder,
            rev_score=rev_score,
            classifier_module=classifier,
            lag_time=args.lag_time,
            training_jitter=args.training_jitter
        )
    else:
        model = VAMPNet(
            embedding_module=embedding_module,
            encoder=encoder,
            vamp_score=vamp_score,
            classifier_module=classifier,
            lag_time=args.lag_time,
            training_jitter=args.training_jitter
        )

    # Apply to your model
    apply_vamp_init(model, method=getattr(args, 'init_method', 'kaiming_normal'))

    # Move model to appropriate device
    device = torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return model


def _train_reversible_three_phase(args, model, train_loader, test_loader, paths, device):
    """RevGraphVAMP three-phase schedule (VAMPU/VAMPS + VAMP-E).

    Distinct from the single-phase path in ``train_model``. See
    ``RevVAMPNet.fit_three_phase`` and claude/REVGRAPHVAMP_TODO.md.
    """
    import torch.nn.functional as F
    act_map = {'exp': torch.exp, 'abs': torch.abs, 'softplus': F.softplus}
    act_name = getattr(args, 'rev_activation', None) or 'exp'
    activation = act_map[act_name]

    missing = [n for n in ('epoch_chi', 'epoch_us', 'epoch_all')
               if getattr(args, n, None) is None]
    if missing:
        raise ValueError(f"--rev_three_phase requires {missing} to be set")

    lr_chi = getattr(args, 'lr_chi', None) or 5e-4
    lr_us = getattr(args, 'lr_us', None) or 5e-4
    lr_all = getattr(args, 'lr_all', None) or 1e-4
    wd = args.weight_decay if getattr(args, 'weight_decay', None) is not None else 1e-5

    print(f"RevGraphVAMP 3-phase schedule: "
          f"chi={args.epoch_chi}@{lr_chi} (VAMP-2), "
          f"us={args.epoch_us}@{lr_us} (VAMP-E), "
          f"all={args.epoch_all}@{lr_all} (VAMP-E); "
          f"activation={act_name}, renorm={getattr(args, 'rev_renorm', False)}")

    model.attach_vampe_layer(
        n_states=args.n_states,
        activation=activation,
        renorm=getattr(args, 'rev_renorm', False),
    )
    return model.fit_three_phase(
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epoch_chi=args.epoch_chi,
        epoch_us=args.epoch_us,
        epoch_all=args.epoch_all,
        lr_chi=lr_chi, lr_us=lr_us, lr_all=lr_all,
        weight_decay=wd,
        save_dir=paths['model_dir'],
        verbose=True,
    )



def apply_vamp_init(model, method='kaiming_normal'):
    """Run init_for_vamp, but preserve encoders that initialise themselves.

    init_for_vamp picks its scheme by sniffing module type names for
    'GCN|GAT|GraphConv|GIN|EdgeConv'. Encoders that match nothing fall through to
    a generic path that is not necessarily appropriate for them -- for PaiNN it is
    actively destructive (NaN forward, silent collapse to VAMP-2 = 1.0; alpha3D
    job 922). Such encoders set ``self_initialized = True`` and keep their weights.
    """
    # Accept either a full VAMPNet (protect model.encoder) or a bare encoder.
    if getattr(model, 'self_initialized', False):
        enc = model
    else:
        enc = getattr(model, 'encoder', None)
    protect = enc is not None and getattr(enc, 'self_initialized', False)
    if protect:
        saved = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    init_for_vamp(model, method=method)
    if protect:
        enc.load_state_dict(saved)
        print(f"init: preserved self-initialised encoder {type(enc).__name__} "
              f"(skipped {method})")
    return model


def train_model(args, model, train_loader, test_loader, paths):
    """Train the model"""
    # Resume capability is checked FIRST, before any expensive setup.  Only
    # VAMPNet.fit supports it: RevVAMPNet overrides fit() with its own loop, and the
    # three-phase path below bypasses fit() entirely.  Requesting resume where it
    # cannot be honoured must fail loudly — silently dropping it would leave a
    # multi-hour run believing it is crash-safe when it is not.
    resume_requested = bool(getattr(args, 'resume_training', False))
    if resume_requested:
        import inspect
        three_phase = (getattr(args, 'reversible', False)
                       and getattr(args, 'rev_three_phase', False))
        if three_phase or 'resume_state_path' not in inspect.signature(model.fit).parameters:
            raise RuntimeError(
                f"--resume_training was requested but this training path "
                f"({'three-phase reversible' if three_phase else type(model).__name__ + '.fit()'}) "
                "does not support resuming. Rerun without --resume_training (accepting "
                "that a crash restarts this model from epoch 0), or add resume support "
                "to that training loop."
            )

    # Set device
    device = torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "cpu")

    # RevGraphVAMP three-phase path (VAMPU/VAMPS + VAMP-E) — bypasses the
    # single-phase optimizer/fit below.
    if getattr(args, 'reversible', False) and getattr(args, 'rev_three_phase', False):
        return _train_reversible_three_phase(
            args, model, train_loader, test_loader, paths, device)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Create LR scheduler (opt-in via --lr_schedule)
    schedule_name = getattr(args, 'lr_schedule', 'none')
    if schedule_name == 'cosine':
        eta_min = getattr(args, 'lr_min', 0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=eta_min
        )
        print(f"LR schedule: cosine annealing {args.lr} -> {eta_min} over {args.epochs} epochs")
    else:
        scheduler = None

    # Print optimizer parameters
    print("\nParameters captured by optimizer:")
    param_count = 0
    param_tensors = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Check if this parameter is in the optimizer
            in_optimizer = False
            for group in optimizer.param_groups:
                for opt_param in group['params']:
                    if opt_param is param:
                        in_optimizer = True
                        break
                if in_optimizer:
                    break

            status = "✓" if in_optimizer else "✗"
            param_count += param.numel() if in_optimizer else 0
            param_tensors += 1 if in_optimizer else 0
            print(f"  {status} {name}: shape={param.shape}, size={param.numel()}")

    print(f"\nTotal parameters in optimizer: {param_count:,} in {param_tensors} tensors")
    print(f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}")



    # Only pass the kwarg when resuming — fit() implementations that do not accept it
    # must not see it at all (capability already validated at the top of this function).
    fit_kwargs = {}
    if resume_requested:
        fit_kwargs['resume_state_path'] = os.path.join(paths['model_dir'], 'resume_state.pt')

    # Train the model
    print(f"Training model on {device}...")
    scores = model.fit(
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        n_epochs=args.epochs,
        device=device,
        learning_rate=args.lr,
        save_dir=paths['model_dir'],
        save_every=args.save_every if args.save_every > 0 else None,
        clip_grad_norm=args.clip_grad,
        plot_scores=True,
        plot_path=paths['scores_plot'],
        smoothing=5,
        verbose=True,
        show_batch_vamp=True,
        check_grad_stats=False,
        sample_validate_every=args.sample_validate_every,
        early_stopping=getattr(args, 'early_stopping_patience', None),
        early_stopping_tol=getattr(args, 'early_stopping_tol', 0.0),
        early_stopping_min_epochs=getattr(args, 'early_stopping_min_epochs', 0),
        **fit_kwargs,
    )

    return scores


def run_training(args, pre_built_model=None):
    """Main function.

    Parameters
    ----------
    args : Namespace
        Training arguments.
    pre_built_model : nn.Module, optional
        When provided, skip :func:`create_model` and use this model as-is.
        Used by the warm-start retrain path to reuse the previous run's
        encoder/embedding/BN state.  The caller is responsible for any
        warm-restart (e.g. ``model.warm_restart_with_new_k``) and for
        ensuring the model's n_states matches ``args.n_states``.
    """
    # Setup output directory
    paths = setup_output_directory(args)

    # Save configuration
    save_config(args, paths)

    # Create dataset and loader
    dataset, train_dataset, train_loader, test_dataset, test_loader = create_dataset_and_loader(args,test_split=args.val_split)

    # Auto-infer feature dimensions from the actual dataset
    sample_t0, _ = dataset[0]
    inferred_node_dim = sample_t0.x.shape[1]
    inferred_edge_dim = sample_t0.edge_attr.shape[1]

    if args.node_dim != inferred_node_dim:
        print(f"Auto-inferred node_dim={inferred_node_dim} from dataset (was {args.node_dim})")
        args.node_dim = inferred_node_dim
    if args.edge_dim != inferred_edge_dim:
        print(f"Auto-inferred edge_dim={inferred_edge_dim} from dataset (was {args.edge_dim})")
        args.edge_dim = inferred_edge_dim

    # Sync to encoder-specific dim fields if they exist
    if hasattr(args, 'ml3_node_dim'):
        args.ml3_node_dim = args.node_dim
    if hasattr(args, 'ml3_edge_dim'):
        args.ml3_edge_dim = args.edge_dim

    # Infer num atoms for later embedding
    args.embedding_in_dim = dataset.n_atoms

    # When using embedding, the encoder receives embedding output, not raw features
    if args.use_embedding:
        args.node_dim = args.embedding_out_dim
        if hasattr(args, 'ml3_node_dim'):
            args.ml3_node_dim = args.embedding_out_dim

    # Model: either freshly-built or caller-supplied (warm-start retrain path)
    if pre_built_model is None:
        model = create_model(args)
        print(f"Created VAMPNet model with {sum(p.numel() for p in model.parameters())} parameters")
    else:
        model = pre_built_model
        device = torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"Using warm-started model with {sum(p.numel() for p in model.parameters())} parameters")

    # Train model
    scores = train_model(args=args,
                         model=model,
                         train_loader=train_loader,
                         test_loader=test_loader,
                         paths=paths)

    print(f"Training completed successfully. Results saved to {paths['run_dir']}")

    # Completion marker.  Written ONLY after the epoch loop returns, so an
    # interrupted run never leaves one behind.  best_model.pt is written on every
    # validation improvement from epoch 1, so its mere existence proves nothing —
    # the orchestrator's resume check reads this file instead (job 877, 2026-08-03).
    write_training_marker(paths, args, scores)

    # Determine device
    if args.cpu is True:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate frames dataset and loader
    # Here we do not need to return pairs, we need to analyze each frame,
    # which is why we need to modify the dataloader a bit to return batches of frames
    dataset, train_dataset, train_loader, _, _ = create_dataset_and_loader(args, is_frame_loader=True)

    # TODO: pre-analysis for CK Tests and ITS Plots
    # Get state transition probabilities, graph embeddings and attention scores
    probs, embeddings, attentions, edge_indices = analyze_vampnet_outputs(model=model,
                                                                          data_loader=train_loader,
                                                                          save_folder=paths['model_dir'],
                                                                          batch_size=args.batch_size if hasattr(args,
                                                                                                                'batch_size') else 32,
                                                                          device=device,
                                                                          return_tensors=False
                                                                          )

    # Get actual timestep of the trajectory
    timestep_override = getattr(args, 'timestep', None)
    inferred_timestep = dataset._infer_timestep(timestep_override_ns=timestep_override) / 1000  # Timestep in nanoseconds

    # ITS lag grid, built in frames of the analysed (strided) trajectory so that
    # every lag is a whole number of frames >= 1. It used to be integer ns from
    # 1, which on a coarse grid (e.g. 2.5 ns frames) rounded the first lags to
    # 0 frames - an identity Koopman matrix and an infinite ITS.
    max_tau_ns = args.max_tau if args.max_tau is not None else 250
    lag_times_ns = build_its_lag_grid(max_tau_ns, inferred_timestep * args.stride)

    # Run Chapman Kolmogorow Test
    run_ck_analysis(
        probs=probs,
        segment_lengths=getattr(train_loader, 'segment_lengths', None),
        save_dir=paths['plot_dir'],
        protein_name=args.protein_name,
        lag_times_ns=[args.lag_time],
        steps=10,
        stride=args.stride,
        timestep=inferred_timestep
    )
    print("CK test complete")

    # Calculate and plot implied timescales
    analyze_implied_timescales(
        probs=probs,
        segment_lengths=getattr(train_loader, 'segment_lengths', None),
        save_dir=paths['plot_dir'],
        protein_name=args.protein_name,
        lag_times_ns=lag_times_ns,
        stride=args.stride,
        timestep=inferred_timestep,
    )
    print("ITS calculation complete")

    return paths['best_model']




if __name__ == "__main__":
    # Parse arguments
    args = parse_train_args()

    # Start logging to output directory
    log_dir = os.path.join(args.output_dir, "logs")
    with PipelineLogger(log_dir=log_dir):
        run_training(args)
