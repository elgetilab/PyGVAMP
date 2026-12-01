"""
Base configuration class for VAMPNet training
"""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import yaml
import json


@dataclass
class BaseConfig:
    """Base configuration class that all configs inherit from"""

    # Dataset parameters
    traj_dir: str = None
    top: str = None
    file_pattern: str = "*.xtc"
    recursive: bool = True
    selection: str = "name CA"
    stride: int = 10
    lag_time: float = 20.0
    continuous: bool = True  # If False, time-lagged pairs won't cross trajectory boundaries
    timestep: Optional[float] = None  # Override trajectory timestep in ns (None = auto-infer)

    # Graph construction
    n_neighbors: int = 4
    node_embedding_dim: int = 16
    gaussian_expansion_dim: int = 16
    # RBF distance basis range (nm).  None = auto-derive from data per-protein
    # (default).  Setting both fixes the basis range so multiple proteins or
    # multiple seeds share a fixed basis — and lets us match the Ghorbani 2022
    # reference's hardcoded dmin=0.0, dmax=3.0 (nm) for villin-style probes.
    distance_min: Optional[float] = None
    distance_max: Optional[float] = None
    # RBF Gaussian width σ (nm).  None = use (distance_max-distance_min)/K
    # (current default).  Set explicitly to override — e.g. 0.2 to match the
    # Ghorbani 2022 reference's σ = step.  Independent of distance_{min,max};
    # all three can be set individually.
    gaussian_var: Optional[float] = None

    # Training parameters
    epochs: int = 100
    batch_size: int = 32
    lr: float = 0.001
    weight_decay: float = 0.0001
    val_split: float = 0.2
    # Train/val partitioning of the time-lagged pair dataset.
    #   "random"  — torch.utils.data.random_split (interleaved; default; the leaky
    #               baseline for autocorrelated MD — see pygv/dataset/splits.py)
    #   "blocked" — temporally blocked split with a lag-width seam buffer (honest)
    split_mode: str = "random"
    n_blocks: int = 10              # number of contiguous blocks for split_mode="blocked"
    split_seed: Optional[int] = None  # RNG for block choice; falls back to `seed`
    clip_grad: Optional[float] = None
    lr_schedule: str = "none"   # "none" | "cosine"
    lr_min: float = 0.0         # eta_min for cosine schedule
    auto_stride: bool = False   # per-lag-time runtime stride: max(1, floor(τ/(10·frame_dt)))
    warm_start_retrains: bool = True   # retrain by swapping only the classifier head (+rev_score)
    max_retrains: int = 5              # safety cap on retrain iterations per experiment
    convergence_check: bool = True     # stop when diagnostic recommends the current k (no change)
    # Requeue survival (job 877 post-mortem, 2026-08-03).  exp_name pins the
    # experiment directory so a restarted job reuses its cache and finished phases;
    # resume_training continues an interrupted model from resume_state.pt rather
    # than restarting it at epoch 0.
    exp_name: Optional[str] = None
    resume_training: bool = False
    # Angular node features (PaiNN pre-test, pygv/dataset/angular.py).
    # 'none' keeps the baseline descriptor exactly as published.
    angular_features: str = 'none'
    angular_bins: int = 8
    # Early-stopping / plateau detection (off by default — patience=None).
    # Typical non-default values:   patience=8, tol=5e-4, min_epochs=10
    # (tol=5e-4 ≈ 0.05%/epoch — sits above the Val-VAMP plateau noise floor
    # and below anything we'd call meaningful progress; validated empirically
    # on ab42_red overnight 2026-04-22).
    early_stopping_patience: Optional[int] = None
    early_stopping_tol: float = 0.0
    early_stopping_min_epochs: int = 0
    # Master RNG seed — drives train/val random_split and dataset random seed.
    # None falls back to the hard-coded default (42) in training.create_dataset_and_loader.
    # Multi-seed sweeps set this per-run via --seed to get distinct splits.
    seed: Optional[int] = None

    # Output and caching
    output_dir: str = "./output"
    cache_dir: str = "./cache"
    use_cache: bool = True
    run_name: Optional[str] = None

    # Model parameters
    encoder_type: str = "schnet"
    n_states: int = 5

    # Optimization
    save_every: int = 10
    sample_validate_every: int = 100

    # Analysis
    protein_name: str = "protein"
    max_tau: Optional[int] = None

    # State discovery
    discover_states: bool = True
    g2v_embedding_dim: int = 512
    g2v_max_degree: int = 3
    g2v_epochs: int = 50
    g2v_min_count: int = 10
    g2v_min_count_decay: Optional[float] = None  # per-degree decay; None = uniform min_count
    g2v_umap_dim: Optional[list] = None  # defaults to [2,3,5,6,7,10] in StateDiscovery
    min_states: int = 2
    max_states: int = 10
    clustering_max_samples: int = 100_000  # Max embeddings for clustering sweep (Graph2Vec trains on all)

    # Analysis
    analysis_max_frames: int = 50_000  # Max frames for analysis inference (report uses 5K)
    pymol: Optional[str] = None  # PyMOL executable for ensemble images; None -> 'pymol' on PATH
    kinetics_max_frames: Optional[int] = None  # Frames for transition matrix/ITS/CK (probs only); None = all

    # State diagnostics
    population_threshold: float = 0.02         # Min state population (fraction) to keep
    jsd_threshold: float = 0.05                # Max JSD for states to be considered redundant

    # Numerical stability
    vamp_epsilon: float = 1e-6          # Regularization for VAMP covariance matrices and eigendecomposition
    training_jitter: float = 1e-6       # Small noise added during training for gradient flow
    edge_norm_eps: float = 1e-8         # Prevents division by zero in edge attribute normalization

    # Reversibility constraints
    reversible: bool = False            # Use RevGraphVAMP (reversible likelihood loss)
    # RevGraphVAMP three-phase schedule (VAMPU/VAMPS + VAMP-E). Requires reversible.
    # Default off → single-phase NLL. See claude/REVGRAPHVAMP_TODO.md.
    rev_three_phase: bool = False
    epoch_chi: Optional[int] = None     # phase 1 (train chi with VAMP-2) epochs
    epoch_us: Optional[int] = None      # phase 2 (freeze chi; train VAMPU/VAMPS) epochs
    epoch_all: Optional[int] = None     # phase 3 (train all with VAMP-E) epochs
    lr_chi: float = 5e-4
    lr_us: float = 5e-4
    lr_all: float = 1e-4
    rev_activation: str = "exp"         # VAMPU/VAMPS kernel activation (exp|abs|softplus)
    rev_renorm: bool = False            # VAMPS w1 renorm heuristic

    # Hardware
    cpu: bool = False

    # Embedding parameters
    use_embedding: bool = True
    embedding_in_dim: int = None  # Will be inferred from dataset
    embedding_hidden_dim: int = 64
    embedding_out_dim: int = 32
    embedding_num_layers: int = 2
    embedding_dropout: float = 0.0
    embedding_act: str = "relu"
    embedding_norm: Optional[str] = None

    # Classifier parameters
    clf_hidden_dim: int = 64
    clf_num_layers: int = 2
    clf_dropout: float = 0.1
    clf_activation: str = "relu"
    clf_norm: Optional[str] = "batch_norm"

    # Weight initialization
    init_method: str = "kaiming_normal"

    # Encoder variant — see pygv/encoder/SCHNET_VERSIONS.md
    encoder_variant: str = "v1"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return asdict(self)

    def to_yaml(self, path: str):
        """Save config to YAML file"""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def to_json(self, path: str):
        """Save config to JSON file"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]):
        """Create config from dictionary"""
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, path: str):
        """Load config from YAML file"""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: str):
        """Load config from JSON file"""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def update(self, **kwargs):
        """Update config with new values"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown config parameter: {key}")

    def merge(self, other_config):
        """Merge with another config (other_config takes precedence)"""
        for key, value in other_config.to_dict().items():
            if value is not None:
                setattr(self, key, value)


# Import encoder-specific configs for backward compatibility
from .model_configs import SchNetConfig, MetaConfig, ML3Config, GINConfig
