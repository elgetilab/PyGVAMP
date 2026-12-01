import argparse


def parse_pipeline_args():
    """Parse command-line arguments for pipeline"""
    parser = argparse.ArgumentParser(
        description='Run complete VAMPNet pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use preset configuration
  python run_pipeline.py --preset medium_schnet --traj_dir ./data --top topology.pdb --cache --hurry

  # Specify lag times and states
  python run_pipeline.py --preset small_meta --traj_dir ./data --top topology.pdb \\
      --lag_times 10 20 50 --n_states 5 8 --cache

  # Custom configuration
  python run_pipeline.py --model schnet --traj_dir ./data --top topology.pdb \\
      --lag_times 10 20 --n_states 5 --epochs 100 --cache
        """
    )

    # Required arguments
    parser.add_argument('--traj_dir', type=str, required=True,
                        help='Directory containing trajectory files')
    parser.add_argument('--top', type=str, required=True,
                        help='Topology file (will be converted if not PDB)')

    # Configuration options
    parser.add_argument('--preset', type=str, default=None,
                        help='Configuration preset (small_schnet, medium_meta, etc.)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model type (schnet, meta, ml3)')

    # Lag times and states
    parser.add_argument('--lag_times', type=float, nargs='+', default=[10.0],
                        help='Lag times in nanoseconds (can specify multiple)')
    parser.add_argument('--n_states', type=int, nargs='+', default=None,
                        help='Number of states (can specify multiple). '
                             'If omitted, determined automatically via state discovery')

    # State discovery
    parser.add_argument('--no_discover_states', action='store_true',
                        help='Disable automatic state discovery (requires --n_states)')
    parser.add_argument('--min_states', type=int, default=None,
                        help='Minimum number of states to test in discovery (default: 2)')
    parser.add_argument('--max_states', type=int, default=None,
                        help='Maximum number of states to test in discovery (default: 10)')

    # Training overrides
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs (overrides preset)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for training and inference (overrides preset)')
    parser.add_argument('--clip_grad', type=float, default=None,
                        help='Gradient clipping max norm (default: disabled)')
    parser.add_argument('--lr_schedule', type=str, default=None,
                        choices=['none', 'cosine'],
                        help="Learning-rate schedule. 'cosine' anneals LR from --lr to --lr_min "
                             "over --epochs. Default: none (constant LR).")
    parser.add_argument('--lr_min', type=float, default=None,
                        help='Minimum LR for cosine schedule (default: 0.0)')
    parser.add_argument('--auto_stride', action='store_true',
                        help="Per-lag-time runtime subsampling.  For each lag τ, use "
                             "stride = max(1, floor(τ / (10·frame_dt))) on top of the "
                             "preprocessing-level stride.  Requires --timestep when no prepared "
                             "dataset with persisted frame_dt exists.  Stride is fixed within a "
                             "lag time (retrains do not change it).")
    parser.add_argument('--warm_start_retrains', action='store_true',
                        help="On retrain, preserve encoder + embedding + BN running stats and "
                             "replace only the classifier head (and the reversible score module "
                             "for --reversible).  Default: enabled.  The optimizer is always "
                             "reinitialised.  Pass --no_warm_start_retrains to disable.")
    parser.add_argument('--no_warm_start_retrains', action='store_true',
                        help="Disable warm-start: retrains rebuild the model from scratch.")
    parser.add_argument('--max_retrains', type=int, default=None,
                        help="Safety cap on retrain iterations per experiment (default: 5).")
    parser.add_argument('--no_convergence_check', action='store_true',
                        help="Run all --max_retrains rounds even if the diagnostic recommends "
                             "the same k the model was just trained with.  By default the loop "
                             "terminates as soon as the recommendation matches the current k.")
    parser.add_argument('--early_stopping_patience', type=int, default=None,
                        help="Enable plateau-based early stopping: stop after this many "
                             "consecutive epochs without a meaningful improvement.  Applies "
                             "to both initial training and retrains.  Off when unset.  "
                             "Suggested non-default: 8.")
    parser.add_argument('--early_stopping_tol', type=float, default=None,
                        help="Relative improvement threshold for the plateau counter.  An "
                             "epoch counts as an improvement only when the gain over the "
                             "plateau reference exceeds this fraction.  Suggested: 5e-4 "
                             "(0.05%% relative, sits above the Val-VAMP plateau noise floor).")
    parser.add_argument('--early_stopping_min_epochs', type=int, default=None,
                        help="Warmup — no early-stopping trigger before this epoch.  Suggested: 10.")
    parser.add_argument('--seed', type=int, default=None,
                        help="Master RNG seed — controls train/val split and dataset-internal "
                             "random state.  Use distinct values (0, 1, 2, ...) across a "
                             "multi-seed sweep.  Default: 42 (historical).")
    # Encoder/graph architecture overrides — override preset defaults for
    # per-experiment reproduction protocols without creating a new preset class.
    parser.add_argument('--hidden_dim', type=int, default=None,
                        help='Encoder hidden dimension (SchNet/GIN).')
    parser.add_argument('--output_dim', type=int, default=None,
                        help='Encoder output dimension.')
    parser.add_argument('--n_interactions', type=int, default=None,
                        help='Number of message-passing layers.')
    parser.add_argument('--n_neighbors', type=int, default=None,
                        help='k-NN graph neighbors.')
    parser.add_argument('--gaussian_expansion_dim', type=int, default=None,
                        help='Number of RBF/Gaussian edge features.')
    # ML3 encoder width/depth — the generic --hidden_dim/--output_dim/
    # --n_interactions above feed the SchNet/GIN path; the ML3 encoder reads
    # its own ml3_* dims, so expose them here too (otherwise ML3 can only run
    # at its preset width via the pipeline CLI, and can't be capacity-matched
    # to the SchNet/GIN baselines).
    # PaiNN encoder (equivariant). Dims default to None -> fall back to the
    # generic --hidden_dim/--output_dim/--n_interactions, so a single-variable
    # encoder swap against the SchNet baseline needs only --model painn.
    parser.add_argument('--painn_hidden_dim', type=int, default=None,
                        help='PaiNN scalar+vector channel width (default: --hidden_dim). '
                             'NOTE PaiNN stores 1 scalar + 3 vector components per '
                             'channel, so equal width is NOT equal capacity vs SchNet.')
    parser.add_argument('--painn_output_dim', type=int, default=None,
                        help='PaiNN graph embedding width (default: --output_dim).')
    parser.add_argument('--painn_n_interactions', type=int, default=None,
                        help='PaiNN (message, update) block pairs (default: --n_interactions).')
    parser.add_argument('--painn_activation', type=str, default=None,
                        choices=['silu', 'tanh', 'relu'],
                        help='Activation inside PaiNN blocks (default silu, as in the paper).')
    parser.add_argument('--painn_cutoff', type=float, default=None,
                        help='PaiNN cosine cutoff radius in coordinate units. Default none: '
                             'the graphs are k-NN, so a hard cutoff would drop neighbours '
                             'the k-NN build deliberately kept.')
    parser.add_argument('--painn_shared_interactions', action='store_true',
                        help='Reuse one PaiNN interaction block across all layers.')
    parser.add_argument('--ml3_node_dim', type=int, default=None,
                        help='ML3 encoder node feature dimension.')
    parser.add_argument('--ml3_edge_dim', type=int, default=None,
                        help='ML3 encoder edge feature dimension (match gaussian_expansion_dim).')
    parser.add_argument('--ml3_hidden_dim', type=int, default=None,
                        help='ML3 encoder hidden dimension.')
    parser.add_argument('--ml3_output_dim', type=int, default=None,
                        help='ML3 encoder output (embedding) dimension; feeds the classifier.')
    parser.add_argument('--ml3_num_layers', type=int, default=None,
                        help='Number of ML3 message-passing layers.')
    parser.add_argument('--distance_min', type=float, default=None,
                        help='Lower bound (nm) of the Gaussian RBF basis range. '
                             'Default: data-derived per-dataset.  Pass with --distance_max '
                             'to pin the basis (e.g. 0.0 / 3.0 to match the Ghorbani 2022 '
                             'reference).')
    parser.add_argument('--distance_max', type=float, default=None,
                        help='Upper bound (nm) of the Gaussian RBF basis range. '
                             'See --distance_min.')
    parser.add_argument('--gaussian_var', type=float, default=None,
                        help='Gaussian width σ (nm) used in the RBF expansion. '
                             'Default: (distance_max-distance_min)/K.  Set '
                             'explicitly to match the Ghorbani 2022 reference '
                             '(σ = 0.2, equal to the basis step).')
    parser.add_argument('--use_attention', dest='use_attention', action='store_const', const=True,
                        default=None, help='Enable attention in the encoder (default off depends on preset).')
    parser.add_argument('--no_use_attention', dest='use_attention', action='store_const', const=False,
                        help='Force-disable attention in the encoder.')
    # Pre-encoder embedding MLP — paired toggle + per-field overrides.
    # When disabled, raw node features (e.g. one-hot atom-type identity) are
    # fed straight into the encoder, which handles the input projection in
    # its first linear layer.
    parser.add_argument('--use_embedding', dest='use_embedding', action='store_const', const=True,
                        default=None, help='Insert a pre-encoder MLP on node features (default depends on preset).')
    parser.add_argument('--no_use_embedding', dest='use_embedding', action='store_const', const=False,
                        help='Skip the pre-encoder MLP; feed raw node features into the encoder.')
    parser.add_argument('--embedding_hidden_dim', type=int, default=None,
                        help='Hidden width of the pre-encoder embedding MLP.')
    parser.add_argument('--embedding_out_dim', type=int, default=None,
                        help='Output width of the pre-encoder embedding MLP (becomes encoder node_dim).')
    parser.add_argument('--embedding_num_layers', type=int, default=None,
                        help='Number of layers in the pre-encoder embedding MLP. 1 = single linear, no activation.')
    parser.add_argument('--embedding_act', type=str, default=None,
                        help='Activation for the pre-encoder embedding MLP (e.g. relu, tanh).')
    parser.add_argument('--embedding_dropout', type=float, default=None,
                        help='Dropout in the pre-encoder embedding MLP.')
    parser.add_argument('--embedding_norm', type=str, default=None,
                        help='Normalization in the pre-encoder embedding MLP (batch_norm, layer_norm, none).')
    # Classifier (softmax) head overrides.
    parser.add_argument('--clf_hidden_dim', type=int, default=None,
                        help='Hidden width of the classifier head.')
    parser.add_argument('--clf_num_layers', type=int, default=None,
                        help='Number of layers in the classifier head. 1 = single linear → softmax.')
    parser.add_argument('--clf_dropout', type=float, default=None,
                        help='Dropout in the classifier head.')
    parser.add_argument('--clf_activation', type=str, default=None,
                        help='Activation in the classifier head (e.g. relu, tanh).')
    parser.add_argument('--clf_norm', type=str, default=None,
                        help='Normalization in the classifier head (batch_norm, layer_norm, none).')
    parser.add_argument('--file_pattern', type=str, default=None,
                        help='Glob for trajectory files within --traj_dir (default: *.xtc).')
    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate.')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='Weight decay / L2.')
    parser.add_argument('--training_jitter', type=float, default=None,
                        help='Std of Gaussian noise added to node features each forward pass during training. '
                             'Acts as a tiny tie-breaker for identical embeddings; set 0.0 to disable.')
    parser.add_argument('--init_method', type=str, default=None,
                        choices=['xavier_normal', 'xavier_uniform',
                                 'kaiming_normal', 'kaiming_uniform',
                                 'orthogonal', 'normal', 'uniform'],
                        help='Weight initialization scheme passed to init_for_vamp. '
                             'Default kaiming_normal is theoretically matched to ReLU; '
                             'use xavier_normal for tanh-activation networks.')
    parser.add_argument('--encoder_variant', type=str, default=None,
                        choices=['v1', 'v2'],
                        help='SchNet encoder variant.  v1 (default): residual loop -> '
                             'pool.  v2: residual loop -> per-atom ReLU -> pool, '
                             'mirroring the Ghorbani 2022 reference.  See '
                             'pygv/encoder/SCHNET_VERSIONS.md.')
    parser.add_argument('--val_split', type=float, default=None,
                        help='Validation fraction (e.g. 0.3 for 70/30).')
    parser.add_argument('--split_mode', type=str, default=None,
                        choices=['random', 'blocked'],
                        help='Train/val partition of time-lagged pairs: "random" '
                             '(interleaved; default) or "blocked" (temporally '
                             'blocked with a lag-width seam buffer — honest split '
                             'for autocorrelated MD).')
    parser.add_argument('--n_blocks', type=int, default=None,
                        help='Number of contiguous blocks for --split_mode blocked (default 10).')
    parser.add_argument('--split_seed', type=int, default=None,
                        help='RNG seed for blocked val-block choice (defaults to --seed).')
    parser.add_argument('--stride', type=int, default=None,
                        help='Frame stride for trajectory loading (overrides preset)')
    parser.add_argument('--selection', type=str, default=None,
                        help='MDTraj atom selection string (overrides preset)')
    parser.add_argument('--timestep', type=float, default=None,
                        help='Override trajectory timestep in nanoseconds. '
                             'Use when the XTC/DCD time metadata is incorrect '
                             '(e.g. --timestep 0.2 for 0.2 ns between frames)')
    parser.add_argument('--reversible', action='store_true',
                        help='Use a reversible (detailed-balance) VAMPNet. Default '
                             'training is the single-phase NLL score; pass '
                             '--rev_three_phase for the faithful RevGraphVAMP '
                             'schedule.')
    # RevGraphVAMP three-phase schedule (Huang 2024). Requires --reversible.
    # chi: train encoder+classifier with VAMP-2; us: freeze chi, train VAMPU/VAMPS
    # with VAMP-E; all: train everything with VAMP-E. See claude/REVGRAPHVAMP_TODO.md.
    parser.add_argument('--rev_three_phase', action='store_true',
                        help='Use the RevGraphVAMP 3-phase schedule (VAMPU/VAMPS + '
                             'VAMP-E) instead of the single-phase NLL. Requires --reversible.')
    parser.add_argument('--epoch_chi', type=int, default=None,
                        help='[3-phase] Epochs for phase 1 (train chi with VAMP-2).')
    parser.add_argument('--epoch_us', type=int, default=None,
                        help='[3-phase] Epochs for phase 2 (freeze chi; train VAMPU/VAMPS with VAMP-E).')
    parser.add_argument('--epoch_all', type=int, default=None,
                        help='[3-phase] Epochs for phase 3 (train all with VAMP-E).')
    parser.add_argument('--lr_chi', type=float, default=None,
                        help='[3-phase] LR for phase 1 (default 5e-4).')
    parser.add_argument('--lr_us', type=float, default=None,
                        help='[3-phase] LR for phase 2 (default 5e-4).')
    parser.add_argument('--lr_all', type=float, default=None,
                        help='[3-phase] LR for phase 3 (default 1e-4).')
    parser.add_argument('--rev_activation', type=str, default=None,
                        choices=['exp', 'abs', 'softplus'],
                        help='[3-phase] Positivity activation for VAMPU/VAMPS kernels '
                             '(default exp, matching deep_rev_msm/RevGraphVAMP).')
    parser.add_argument('--rev_renorm', action='store_true',
                        help='[3-phase] Enable the VAMPS w1 renorm heuristic (default off).')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage even if CUDA is available')
    parser.add_argument('--no_continuous', action='store_true',
                        help='Treat each trajectory file as independent '
                             '(time-lagged pairs will not cross file boundaries). '
                             'Use this for datasets of independent runs; the default '
                             'concatenates all files as one trajectory and warns when '
                             'many files are loaded that way.')
    parser.add_argument('--pymol', type=str, default=None,
                        help='PyMOL executable (path or command name) for the '
                             'optional state-ensemble images. Default: "pymol" on '
                             'PATH; when none is found the images are skipped and '
                             'the PyMOL script is left for running by hand.')

    parser.add_argument('--kinetics_max_frames', type=int, default=None,
                        help='Frames used for the transition matrix, ITS and CK '
                             '(a cheap probabilities-only pass). Default: all frames. '
                             'Set it (e.g. 2000000) to cap inference time on very large '
                             'datasets; frames are then taken as contiguous blocks.')

    # State diagnostics
    parser.add_argument('--population_threshold', type=float, default=None,
                        help='Min state population fraction (default: 0.02)')
    parser.add_argument('--jsd_threshold', type=float, default=None,
                        help='JSD threshold for redundancy detection (default: 0.05)')

    # Pipeline control
    parser.add_argument('--cache', action='store_true',
                        help='Cache datasets for faster re-training')
    parser.add_argument('--hurry', action='store_true',
                        help='Use larger stride (up to 10) to speed up processing')

    # Output
    parser.add_argument('--output_dir', type=str, default='./experiments',
                        help='Output directory for experiments')
    parser.add_argument('--protein_name', type=str, default='protein',
                        help='Protein name for labeling')

    # Resume options
    parser.add_argument('--resume', type=str, default=None,
                        help="Resume from experiment directory. Pass 'auto' to reuse the "
                             "newest exp_* directory under --output_dir, which is what a "
                             "requeued SLURM job wants.")
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Fixed experiment directory name instead of the default '
                             'exp_<protein>_<timestamp>. Makes a requeued job land in the '
                             'same directory and reuse its cache and finished phases.')
    parser.add_argument('--resume_training', action='store_true',
                        help='Resume interrupted training from the newest resume_state.pt '
                             '(optimizer, scheduler, epoch and RNG state), instead of '
                             'restarting that model from epoch 0. Requires --save_every > 0.')
    parser.add_argument('--angular_features', type=str, default=None,
                        choices=['none', 'chain', 'knn', 'both'],
                        help="Append angular node features to the graph (PaiNN pre-test). "
                             "'chain' = Ca pseudo bond angle + SIGNED pseudo dihedral (carries "
                             "handedness, which a pairwise distance matrix cannot represent); "
                             "'knn' = Gaussian-expanded neighbour-centre-neighbour angle "
                             "distribution (reflection-even, adds angular resolution only); "
                             "'both' = concatenation. Default 'none' (baseline unchanged). "
                             "Computed per frame at graph-build time, so existing caches stay valid.")
    parser.add_argument('--angular_bins', type=int, default=None,
                        help="Soft bins for the 'knn' angular descriptor (default 8).")
    parser.add_argument('--save_every', type=int, default=None,
                        help='Write a checkpoint and refresh resume_state.pt every N epochs. '
                             'Sets how much work a crash costs when --resume_training is on. '
                             '0 disables checkpointing entirely (and with it, resume).')
    parser.add_argument('--skip_preparation', action='store_true',
                        help='Skip preparation phase')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training phase')
    parser.add_argument('--only_analysis', action='store_true',
                        help='Only run analysis phase')

    # Preview / validation modes
    parser.add_argument('--dry_run', action='store_true',
                        help='Preview the pipeline configuration and planned experiments without running anything')
    parser.add_argument('--validate_only', action='store_true',
                        help='Validate configuration (topology, trajectories, lag times) then exit')

    return parser.parse_args()