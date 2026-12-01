"""
VAMPNet Dataset - Unified implementation with optional amino acid encoding.

This module provides a unified VAMPNetDataset class that can create graph representations
from MD trajectories with either one-hot node encoding or amino acid property encoding.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.data import Data
import mdtraj as md
from typing import List, Optional, Literal
import pickle
import warnings
from tqdm import tqdm

from pygv.utils.features import get_amino_acid_features, get_amino_acid_labels
from pygv.dataset.angular import build_angular_features, angular_feature_dim


# File count from which continuous=True concatenation is flagged. A single run
# split into segments (DESRES .dcd chunks, GROMACS -cpi continuations) is the
# legitimate continuous case and is usually a handful to a few dozen files; a
# dataset of independent runs (Abeta42: 5119 files) is the case this catches.
CONTINUOUS_MANY_FILES = 10


def continuous_seam_warning(n_files: int, continuous: bool,
                            threshold: int = CONTINUOUS_MANY_FILES) -> Optional[str]:
    """Message warning that many files are being joined as one trajectory.

    With ``continuous=True`` every file boundary is treated as a real time step:
    the last frame of one file is paired with the first frames of the next. That
    is right for segments of one run and wrong for independent runs, where each
    of the ``n_files - 1`` seams contributes ``lag_frames`` spurious pairs to
    training. Returns None when there is nothing to warn about.

    Only a warning: the default is left alone because changing it would change
    the training data, and so the results, of every existing campaign.
    """
    if not continuous or n_files < threshold:
        return None
    return (
        f"{n_files} trajectory files are concatenated as ONE continuous trajectory "
        f"(continuous=True, the default): each of the {n_files - 1} file seams is "
        f"treated as a single time step and time-lagged training pairs cross it. "
        f"That is only correct if the files are consecutive segments of one run "
        f"(e.g. DESRES .dcd chunks). If they are independent simulations, pass "
        f"--no_continuous (config.continuous = False) so pairs stay inside each file."
    )


class VAMPNetDataset(Dataset):
    """
    VAMPNet dataset for creating graph representations from MD trajectories.

    This dataset converts molecular dynamics trajectories into time-lagged pairs of
    graphs suitable for training VAMPNet models. Each molecular structure is represented
    as a k-nearest neighbor graph with Gaussian-expanded edge features.

    Parameters
    ----------
    trajectory_files : List[str]
        List of MD trajectory files (.xtc, .dcd, etc.)
    topology_file : str
        Topology file for the trajectories (.pdb)
    lag_time : float, default=1
        Time lag between pairs (in nanoseconds)
    n_neighbors : int, default=10
        Number of nearest neighbors for graph construction
    node_embedding_dim : int, default=16
        Dimension of node embeddings (used for positional encoding)
    gaussian_expansion_dim : int, default=16
        Dimension of Gaussian expansion for edge features
    distance_min : float, optional
        Minimum distance for Gaussian expansion (auto-determined if None)
    distance_max : float, optional
        Maximum distance for Gaussian expansion (auto-determined if None)
    gaussian_var : float, optional
        Width σ of the Gaussian basis functions in nm.  If None, σ is computed
        as (distance_max-distance_min)/K (the current default).  Set explicitly
        to override — e.g. 0.2 to match the Ghorbani 2022 reference.
    selection : str, default="name CA"
        MDTraj selection string for atoms to include
    seed : int, default=42
        Random seed for reproducibility
    stride : int, default=1
        Process every 'stride' frames from trajectories
    chunk_size : int, default=1000
        Number of frames to process at once (memory management)
    cache_dir : str, optional
        Directory to save/load cached data
    use_cache : bool, default=True
        Whether to use cached data if available
    use_amino_acid_encoding : bool, default=False
        If True, use amino acid property-based node features.
        If False, use one-hot encoding for node features.
    amino_acid_feature_type : str, default="labels"
        Type of amino acid features to use when use_amino_acid_encoding=True.
        Options: "labels" (integer labels 0-20) or "properties" (4D property vector)
    continuous : bool, default=True
        If True, treat all trajectory files as one continuous trajectory (original behavior).
        If False, treat each trajectory file as independent - time-lagged pairs will not
        cross trajectory boundaries. Use False when trajectories are from independent
        simulations (e.g., multiple replicas, different starting conditions).
    runtime_stride : int, default=1
        Post-cache subsampling factor applied to the time-lagged pair index lists.
        Orthogonal to ``stride``: ``stride`` is baked into the cached frames during
        preprocessing, while ``runtime_stride`` picks every Nth (t0, t1) pair after
        the cache is loaded. Used by the auto-stride feature to vary effective
        density per lag time without recomputing the cache.
    """

    def __init__(
            self,
            trajectory_files: List[str],
            topology_file: str,
            lag_time: float = 1,
            n_neighbors: int = 10,
            node_embedding_dim: int = 16,
            gaussian_expansion_dim: int = 16,
            distance_min: Optional[float] = None,
            distance_max: Optional[float] = None,
            gaussian_var: Optional[float] = None,
            selection: str = "name CA",
            seed: int = 42,
            stride: int = 1,
            chunk_size: int = 1000,
            cache_dir: Optional[str] = None,
            use_cache: bool = True,
            use_amino_acid_encoding: bool = False,
            amino_acid_feature_type: Literal["labels", "properties"] = "labels",
            continuous: bool = True,
            timestep: Optional[float] = None,
            runtime_stride: int = 1,
            angular_features: str = 'none',
            angular_bins: int = 8,
    ):
        super(VAMPNetDataset, self).__init__()

        self.trajectory_files = trajectory_files
        self.topology_file = topology_file
        self.lag_time = lag_time
        self.n_neighbors = n_neighbors
        self.node_embedding_dim = node_embedding_dim
        self.gaussian_expansion_dim = gaussian_expansion_dim
        self.gaussian_var = gaussian_var
        self.selection = selection
        self.stride = stride
        self.chunk_size = chunk_size
        self.cache_dir = cache_dir
        self.use_amino_acid_encoding = use_amino_acid_encoding
        self.amino_acid_feature_type = amino_acid_feature_type
        self.continuous = continuous
        self.timestep_override_ns = timestep
        if runtime_stride < 1:
            raise ValueError(f"runtime_stride must be >= 1, got {runtime_stride}")
        self.runtime_stride = int(runtime_stride)
        # Angular node features (PaiNN pre-test, see pygv/dataset/angular.py).
        # Computed per frame at graph-build time, NOT cached: the cache stores raw
        # frames, so enabling this does not invalidate any existing cache.
        # Validated here so a typo fails at construction, not 3 hours into a run.
        angular_feature_dim(angular_features, angular_bins)
        self.angular_features = angular_features or 'none'
        self.angular_bins = int(angular_bins)
        # Populated by _infer_timestep() or _load_from_cache().  Used by the
        # auto-stride feature in the orchestrator.
        self.raw_timestep_ps: Optional[float] = None

        # Frame-invariant caches, populated lazily.  Cleared per process,
        # so each DataLoader worker rebuilds its own (identical) copies.
        self._frames_t: Optional[torch.Tensor] = None
        self._node_attr_cache: dict = {}
        self._rbf_centers: Optional[torch.Tensor] = None
        self._rbf_inv_sigma2: Optional[float] = None

        # Create cache directory if it doesn't exist
        if self.cache_dir and not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        # Set random seed for reproducibility
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Load topology (needed for amino acid encoding and atom selection)
        self.topology = md.load_topology(self.topology_file)

        # Load from cache or process trajectories
        cache_loaded = False
        if use_cache and self.cache_dir:
            cache_loaded = self._load_from_cache()

        if not cache_loaded:
            # Check if lag time is compatible with trajectory timestep and stride
            self._infer_timestep(timestep_override_ns=self.timestep_override_ns)

            # Process trajectories and create graphs
            self._process_trajectories()

            # Create trainable node embeddings
            self.node_embeddings = torch.nn.Parameter(
                torch.zeros(self.n_atoms, self.node_embedding_dim)
            )

            # Initialize using position encoding (better than random for large graphs)
            self._initialize_node_embeddings()

            # Determine min and max distances for Gaussian expansion
            if distance_min is None or distance_max is None:
                self._determine_distance_range()
            else:
                self.distance_min = distance_min
                self.distance_max = distance_max

            # Create time-lagged pairs for VAMPNet
            self._create_time_lagged_pairs()

            # Save processed data to cache
            if self.cache_dir:
                self._save_to_cache()

        # Many files joined as one trajectory: say so (both load paths).
        seam_msg = continuous_seam_warning(len(self.trajectory_files or []), self.continuous)
        if seam_msg:
            print(f"WARNING: {seam_msg}")
            warnings.warn(seam_msg, UserWarning, stacklevel=2)

        # Apply runtime subsampling to the time-lagged pair index lists.  Runs on
        # both the fresh-process and cache-load paths so the cache stays at
        # full density and is reusable across different runtime_stride values.
        if self.runtime_stride > 1:
            n_before = len(self.t0_indices)
            self.t0_indices = list(self.t0_indices[::self.runtime_stride])
            self.t1_indices = list(self.t1_indices[::self.runtime_stride])
            n_after = len(self.t0_indices)
            print(f"Runtime subsample: stride={self.runtime_stride}, "
                  f"{n_before} -> {n_after} pairs")

    def _process_trajectories(self):
        """Process trajectory files and select atoms with tqdm progress.

        Also tracks trajectory boundaries for non-continuous trajectory handling.
        """
        print(f"Processing {len(self.trajectory_files)} trajectory files...")

        self.frames = []
        self.atom_indices = None
        self.trajectory_boundaries = [0]  # Start indices of each trajectory

        for traj_file in tqdm(self.trajectory_files, desc="Trajectory files", unit="file"):
            try:
                traj = md.load(traj_file, top=self.topology_file)

                if self.atom_indices is None:
                    self.atom_indices = traj.topology.select(self.selection)
                    if len(self.atom_indices) == 0:
                        raise ValueError(f"Selection '{self.selection}' returned no atoms")
                    print(f"Selected {len(self.atom_indices)} atoms with selection: '{self.selection}'")

                traj = traj[::self.stride]
                coords = traj.xyz[:, self.atom_indices, :]
                self.frames.extend(coords)

                # Track where this trajectory ends (= where next one starts)
                self.trajectory_boundaries.append(len(self.frames))

            except Exception as e:
                print(f"Error processing {traj_file}: {str(e)}")
                continue

        if not self.frames:
            raise ValueError("No frames were loaded from trajectories")

        self.frames = np.array(self.frames)
        # Pre-convert to a torch tensor once so __getitem__ doesn't copy
        # numpy -> torch on every call.  Shares memory when possible.
        self._frames_t = torch.as_tensor(self.frames, dtype=torch.float32)
        self.n_frames = len(self.frames)
        self.n_atoms = len(self.atom_indices)

        # Report trajectory info
        n_trajectories = len(self.trajectory_boundaries) - 1
        if n_trajectories > 1:
            frames_per_traj = [self.trajectory_boundaries[i+1] - self.trajectory_boundaries[i]
                              for i in range(n_trajectories)]
            print(f"Loaded {n_trajectories} trajectories with frames: {frames_per_traj}")
            if not self.continuous:
                print(f"Non-continuous mode: pairs will not cross trajectory boundaries")

        print(f"Total frames: {self.n_frames}, Atoms per frame: {self.n_atoms}")

    def _determine_distance_range(self):
        """Determine minimum and maximum distances from data samples."""
        print("Calculating distance range from data samples...")

        sample_size = self.n_frames
        indices = np.random.choice(self.n_frames, sample_size, replace=False)

        min_distances = []
        max_distances = []

        for idx in tqdm(indices, desc="Computing distance range", unit="frame"):
            coords = self.frames[idx]
            distances = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :]) ** 2, axis=2))
            np.fill_diagonal(distances, -1)
            valid_distances = distances[distances > 0]

            if len(valid_distances) > 0:
                min_distances.append(np.min(valid_distances))
                max_distances.append(np.max(valid_distances))

        if not min_distances or not max_distances:
            raise ValueError("No valid distances found across samples")

        self.distance_min = float(np.min(min_distances))
        self.distance_max = float(np.max(max_distances))

        print(f"Distance range: {self.distance_min:.2f} to {self.distance_max:.2f} Å")

    def _create_time_lagged_pairs(self):
        """Create time-lagged pairs of frame indices.

        When continuous=True (default), pairs can span across trajectory boundaries.
        When continuous=False, pairs that would cross trajectory boundaries are excluded.
        """
        if self.continuous:
            # Original behavior: treat all frames as one continuous trajectory
            self.t0_indices = list(range(self.n_frames - self.lag_frames))
            self.t1_indices = list(range(self.lag_frames, self.n_frames))
        else:
            # Non-continuous: only create pairs within the same trajectory
            self.t0_indices = []
            self.t1_indices = []

            n_trajectories = len(self.trajectory_boundaries) - 1
            for traj_idx in range(n_trajectories):
                traj_start = self.trajectory_boundaries[traj_idx]
                traj_end = self.trajectory_boundaries[traj_idx + 1]
                traj_length = traj_end - traj_start

                # Only create pairs if trajectory is long enough for the lag
                if traj_length > self.lag_frames:
                    # Valid t0 indices: from traj_start to (traj_end - lag_frames - 1)
                    for t0 in range(traj_start, traj_end - self.lag_frames):
                        t1 = t0 + self.lag_frames
                        self.t0_indices.append(t0)
                        self.t1_indices.append(t1)
                else:
                    print(f"Warning: Trajectory {traj_idx} has {traj_length} frames, "
                          f"which is less than lag_frames={self.lag_frames}. Skipping.")

        n_pairs = len(self.t0_indices)
        print(f"Created {n_pairs} time-lagged pairs with lag time {self.lag_time} and "
              f"{self.lag_frames} lag frames. 1 lag frame == {self.lag_time / self.lag_frames} ns")

        if not self.continuous:
            # Report how many pairs were excluded
            max_possible = self.n_frames - self.lag_frames
            excluded = max_possible - n_pairs
            if excluded > 0:
                print(f"Non-continuous mode excluded {excluded} cross-boundary pairs")

    def _compute_gaussian_expanded_distances(self, distances):
        """
        Compute Gaussian expanded distances.

        Formula: e_t(i,j) = exp(-(d_ij - μ_t)²/σ²)
        where μ_t = dmin + t * (dmax - dmin)/K and σ = (dmax - dmin)/K
        Entries with distance < 0 are treated as sentinels and yield a
        zero feature row.
        """
        self._ensure_rbf_buffers(device=distances.device)
        # (..., 1) - (K,) -> (..., K), elementwise broadcast.
        delta = distances.unsqueeze(-1) - self._rbf_centers
        expanded = torch.exp(-(delta ** 2) * self._rbf_inv_sigma2)
        # Preserve sentinel behavior: distance < 0 -> zero row.  Multiplying
        # by a float mask is cheaper than gather/scatter.
        valid = (distances >= 0).to(expanded.dtype).unsqueeze(-1)
        return expanded * valid

    def _ensure_rbf_buffers(self, device=None):
        """Populate RBF centers and 1/σ² lazily; reused across calls.

        Uses ``getattr`` so callers that bypass ``__init__`` (e.g. unit
        tests using ``__new__``) still work.
        """
        if getattr(self, '_rbf_centers', None) is not None:
            return
        K = self.gaussian_expansion_dim
        d_range = self.distance_max - self.distance_min
        sigma = self.gaussian_var if self.gaussian_var is not None else d_range / K
        self._rbf_centers = torch.linspace(
            self.distance_min, self.distance_max, K,
            device=device, dtype=torch.float32,
        )
        self._rbf_inv_sigma2 = 1.0 / (sigma ** 2)

    def _initialize_node_embeddings(self):
        """Initialize node embeddings with position encoding for better gradient flow."""
        import math

        embeddings = torch.zeros(self.n_atoms, self.node_embedding_dim)
        position = torch.arange(0, self.n_atoms).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.node_embedding_dim, 2) *
                             -(math.log(10000.0) / self.node_embedding_dim))

        embeddings[:, 0::2] = torch.sin(position * div_term)

        if self.node_embedding_dim > 1:
            if div_term.size(0) < self.node_embedding_dim // 2 + self.node_embedding_dim % 2:
                remaining = self.node_embedding_dim // 2 + self.node_embedding_dim % 2 - div_term.size(0)
                extension = torch.exp(torch.arange(div_term.size(0), div_term.size(0) + remaining) *
                                      -(math.log(10000.0) / self.node_embedding_dim))
                div_term = torch.cat([div_term, extension])

            embeddings[:, 1::2] = torch.cos(position * div_term[:self.node_embedding_dim // 2])

        self.node_embeddings = embeddings

    def _create_node_features(self, use_amino_acid_encoding: bool = None):
        """
        Return frame-invariant node features, cached per encoding mode.

        Callers must not mutate the returned tensor in place — it is
        shared across all ``__getitem__`` calls for the same encoding.

        Parameters
        ----------
        use_amino_acid_encoding : bool, optional
            Override the instance setting. If None, uses self.use_amino_acid_encoding.

        Returns
        -------
        torch.Tensor
            Node feature tensor.
        """
        if use_amino_acid_encoding is None:
            use_amino_acid_encoding = self.use_amino_acid_encoding

        cache = getattr(self, '_node_attr_cache', None)
        if cache is None:
            cache = {}
            self._node_attr_cache = cache

        key = bool(use_amino_acid_encoding)
        cached = cache.get(key)
        if cached is not None:
            return cached

        cached = self._build_node_features(use_amino_acid_encoding)
        cache[key] = cached
        return cached

    def _build_node_features(self, use_amino_acid_encoding: bool):
        """Construct node features for the given encoding mode (uncached)."""
        if use_amino_acid_encoding:
            # Amino acid-based node features
            if self.amino_acid_feature_type == "properties":
                # 4D property vector: [hydrophobic, polar, charged, aromatic]
                node_attr = torch.zeros(self.n_atoms, 4)
                for i, atom_idx in enumerate(self.atom_indices):
                    residue = self.topology.atom(atom_idx).residue
                    properties = get_amino_acid_features(residue.name)
                    node_attr[i] = torch.tensor(properties, dtype=torch.float32)
            else:
                # Integer labels (0-20)
                node_attr = torch.zeros(self.n_atoms, 1)
                for i, atom_idx in enumerate(self.atom_indices):
                    residue = self.topology.atom(atom_idx).residue
                    label = get_amino_acid_labels(residue.name)
                    node_attr[i] = torch.tensor(label, dtype=torch.float32)
        else:
            # One-hot encoding (n_atoms × n_atoms identity matrix)
            node_attr = torch.eye(self.n_atoms)

        return node_attr

    def _create_graph_from_frame(self, frame_idx: int, use_amino_acid_encoding: bool = None):
        """
        Create a graph representation for a single frame.

        Parameters
        ----------
        frame_idx : int
            Index of the frame to process
        use_amino_acid_encoding : bool, optional
            Override the instance setting for amino acid encoding.
            If None, uses self.use_amino_acid_encoding.

        Returns
        -------
        torch_geometric.data.Data
            Graph representation of the frame
        """
        if use_amino_acid_encoding is None:
            use_amino_acid_encoding = self.use_amino_acid_encoding

        # Frames are pre-converted to torch in _process_trajectories /
        # _load_from_cache / from_cache; index directly.
        coords = self._frames_t[frame_idx]

        # Pairwise distances
        diff = coords.unsqueeze(1) - coords.unsqueeze(0)
        distances = torch.sqrt((diff ** 2).sum(dim=2))

        # kNN: inflate self-distances on a copy so they never appear in
        # topk(largest=False).  `distances` itself keeps its real values
        # for the edge-distance lookup below.
        distances_self_inf = distances.clone()
        distances_self_inf.fill_diagonal_(float('inf'))

        # Honor the legacy clamp: never request more neighbors than exist.
        k = min(self.n_neighbors, max(0, self.n_atoms - 1))
        _, nn_indices = torch.topk(distances_self_inf, k, dim=1, largest=False)
        # nn_indices: (n_atoms, k); each row is sorted ascending by distance.

        # Build edge_index in deterministic row-major order.  Preserve the
        # legacy [target, source] convention for message-passing direction
        # (the original code did `(target, source) for source, target in edge_set`).
        src_row = torch.arange(self.n_atoms, device=distances.device) \
                       .unsqueeze(1).expand(-1, k).reshape(-1)
        tgt_col = nn_indices.reshape(-1)
        edge_index = torch.stack([tgt_col, src_row], dim=0)

        edge_distances = distances[src_row, tgt_col]
        edge_attr = self._compute_gaussian_expanded_distances(edge_distances)

        node_attr = self._create_node_features(use_amino_acid_encoding)

        # Append per-frame angular features.  These are frame-DEPENDENT, so they
        # cannot live in the frame-invariant _create_node_features cache.
        # getattr, not attribute access: tests and legacy paths build stubs via
        # VAMPNetDataset.__new__ which never runs __init__.
        _ang_mode = getattr(self, 'angular_features', 'none')
        if _ang_mode != 'none':
            ang = build_angular_features(
                _ang_mode, coords, edge_index, getattr(self, 'angular_bins', 8))
            node_attr = torch.cat([node_attr, ang], dim=1)

        graph = Data(
            x=node_attr,
            edge_index=edge_index,
            edge_attr=edge_attr,
            # Node positions. Required by equivariant encoders (PaiNN), which need
            # the DIRECTION of r_ij and not just its magnitude -- the pairwise
            # distance computed above discards direction. Cheap (n_atoms x 3, far
            # smaller than edge_attr) and inert for the distance-only encoders.
            pos=coords,
            num_nodes=self.n_atoms,
        )

        return graph

    def __len__(self):
        """Return the number of time-lagged pairs."""
        return len(self.t0_indices)

    def __getitem__(self, idx):
        """Get a time-lagged pair of graphs for the given index."""
        t0_idx = self.t0_indices[idx]
        t1_idx = self.t1_indices[idx]

        graph_t0 = self._create_graph_from_frame(t0_idx)
        graph_t1 = self._create_graph_from_frame(t1_idx)

        return graph_t0, graph_t1

    def get_graph(self, idx: int, use_amino_acid_encoding: bool = None):
        """
        Get graph for a specific frame (without time-lagging).

        Parameters
        ----------
        idx : int
            Frame index
        use_amino_acid_encoding : bool, optional
            Override encoding setting for this call

        Returns
        -------
        torch_geometric.data.Data
            Graph for the specified frame
        """
        return self._create_graph_from_frame(idx, use_amino_acid_encoding)

    def _get_cache_filename(self):
        """Generate a unique cache filename based on dataset parameters."""
        import hashlib
        traj_hash = hashlib.md5(str(sorted(self.trajectory_files)).encode()).hexdigest()[:8]
        cont_flag = "cont" if self.continuous else "noncont"
        cache_name = f"vampnet_data_{traj_hash}_lag{self.lag_time}_nn{self.n_neighbors}_str{self.stride}_{cont_flag}.pkl"
        return os.path.join(self.cache_dir, cache_name)

    def _save_to_cache(self):
        """Save processed data to cache file."""
        if not self.cache_dir:
            print("No cache directory specified. Skipping cache save.")
            return False

        cache_file = self._get_cache_filename()
        print(f"Saving dataset to cache: {cache_file}")

        data = {
            'frames': self.frames,
            'atom_indices': self.atom_indices,
            'distance_min': self.distance_min,
            'distance_max': self.distance_max,
            't0_indices': self.t0_indices,
            't1_indices': self.t1_indices,
            'n_frames': self.n_frames,
            'n_atoms': self.n_atoms,
            'trajectory_boundaries': self.trajectory_boundaries,
            'raw_timestep_ps': self.raw_timestep_ps,
            'config': {
                'lag_time': self.lag_time,
                'n_neighbors': self.n_neighbors,
                'node_embedding_dim': self.node_embedding_dim,
                'gaussian_expansion_dim': self.gaussian_expansion_dim,
                'selection': self.selection,
                'stride': self.stride,
                'trajectory_files': self.trajectory_files,
                'topology_file': self.topology_file,
                'use_amino_acid_encoding': self.use_amino_acid_encoding,
                'amino_acid_feature_type': self.amino_acid_feature_type,
                'continuous': self.continuous,
            }
        }

        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"Dataset successfully cached to {cache_file}")
            return True
        except Exception as e:
            print(f"Error saving dataset to cache: {str(e)}")
            return False

    def _load_from_cache(self):
        """Load processed data from cache if available."""
        if not self.cache_dir:
            return False

        cache_file = self._get_cache_filename()

        if not os.path.exists(cache_file):
            print(f"No cache file found at {cache_file}")
            return False

        print(f"Loading dataset from cache: {cache_file}")

        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)

            self.frames = data['frames']
            self._frames_t = torch.as_tensor(self.frames, dtype=torch.float32)
            self.atom_indices = data['atom_indices']
            self.distance_min = data['distance_min']
            self.distance_max = data['distance_max']
            self.t0_indices = data['t0_indices']
            self.t1_indices = data['t1_indices']
            self.n_frames = data['n_frames']
            self.n_atoms = data['n_atoms']
            self.trajectory_boundaries = data.get('trajectory_boundaries', [0, self.n_frames])
            # Older caches may not have this key; fall back to user override
            # converted to ps, or None (the orchestrator will re-probe if needed).
            cached_ts = data.get('raw_timestep_ps')
            if cached_ts is None and self.timestep_override_ns is not None:
                cached_ts = self.timestep_override_ns * 1000.0
            self.raw_timestep_ps = cached_ts

            cached_config = data['config']
            if (cached_config['lag_time'] != self.lag_time or
                    cached_config['n_neighbors'] != self.n_neighbors or
                    cached_config['gaussian_expansion_dim'] != self.gaussian_expansion_dim or
                    cached_config['selection'] != self.selection or
                    cached_config['stride'] != self.stride or
                    cached_config.get('continuous', True) != self.continuous):
                print("Warning: Current configuration doesn't match cached configuration.")
                print("Using cached data anyway, but consider regenerating if needed.")

            print(f"Successfully loaded dataset from cache: {self.n_frames} frames, {self.n_atoms} atoms")
            return True
        except Exception as e:
            print(f"Error loading dataset from cache: {str(e)}")
            return False

    def _infer_timestep(self, timestep_override_ns: float = None) -> float:
        """
        Infer the trajectory timestep in picoseconds and check lag time compatibility.

        Parameters
        ----------
        timestep_override_ns : float, optional
            User-provided timestep in nanoseconds. If given, this is used
            instead of reading from the trajectory time metadata.

        Returns
        -------
        float
            Timestep in picoseconds

        Raises
        ------
        ValueError
            If timestep can't be determined or lag time is incompatible
        """
        if not self.trajectory_files:
            raise ValueError("No trajectory files provided")

        if timestep_override_ns is not None:
            timestep = timestep_override_ns * 1000.0  # Convert ns to ps
            print(f"Using user-specified timestep: {timestep_override_ns} ns ({timestep:.3f} ps)")
        else:
            try:
                traj_iterator = md.iterload(self.trajectory_files[0], top=self.topology_file, chunk=2)
                first_chunk = next(traj_iterator)

                if len(first_chunk.time) < 2:
                    raise ValueError("Trajectory must have at least 2 frames to infer timestep")

                timestep = first_chunk.time[1] - first_chunk.time[0]
            except Exception as e:
                print(f"Warning: Could not determine timestep from trajectory time data: {str(e)}")
                timestep = None

        lag_time_ps = self.lag_time * 1000.0
        effective_timestep = timestep * self.stride

        if lag_time_ps % effective_timestep != 0:
            closest_achievable = round(lag_time_ps / effective_timestep) * effective_timestep
            raise ValueError(
                f"Requested lag time of {self.lag_time} ns ({lag_time_ps} ps) cannot be achieved "
                f"with timestep of {timestep} ps and stride of {self.stride}. "
                f"The effective timestep is {effective_timestep} ps. "
                f"Consider using a lag time of {closest_achievable / 1000.0:.3f} ns instead, "
                f"or adjust the stride to {int(lag_time_ps / timestep)}."
            )

        self.lag_frames = int(lag_time_ps / effective_timestep)
        self.raw_timestep_ps = float(timestep)

        print(f"Trajectory timestep: {timestep:.3f} ps")
        print(f"Effective timestep with stride {self.stride}: {effective_timestep:.3f} ps")
        print(f"Lag time: {self.lag_time:.3f} ns ({lag_time_ps} ps, {self.lag_frames} frames)")

        return timestep

    @classmethod
    def from_cache(cls, cache_file: str, node_embedding_dim: int = 16):
        """
        Create a dataset directly from a cache file.

        Parameters
        ----------
        cache_file : str
            Path to the cache file
        node_embedding_dim : int, default=16
            Node embedding dimension

        Returns
        -------
        VAMPNetDataset
            Dataset loaded from cache
        """
        if not os.path.exists(cache_file):
            raise FileNotFoundError(f"Cache file not found: {cache_file}")

        print(f"Creating dataset from cache file: {cache_file}")

        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)

            instance = cls.__new__(cls)
            super(VAMPNetDataset, instance).__init__()

            instance.frames = data['frames']
            instance._frames_t = torch.as_tensor(instance.frames, dtype=torch.float32)
            instance._node_attr_cache = {}
            instance._rbf_centers = None
            instance._rbf_inv_sigma2 = None
            instance.atom_indices = data['atom_indices']
            instance.distance_min = data['distance_min']
            instance.distance_max = data['distance_max']
            instance.t0_indices = data['t0_indices']
            instance.t1_indices = data['t1_indices']
            instance.n_frames = data['n_frames']
            instance.n_atoms = data['n_atoms']
            instance.trajectory_boundaries = data.get('trajectory_boundaries', [0, data['n_frames']])

            config = data['config']
            instance.lag_time = config['lag_time']
            instance.n_neighbors = config['n_neighbors']
            instance.gaussian_expansion_dim = config['gaussian_expansion_dim']
            instance.selection = config['selection']
            instance.stride = config['stride']
            instance.trajectory_files = config['trajectory_files']
            instance.topology_file = config['topology_file']
            instance.use_amino_acid_encoding = config.get('use_amino_acid_encoding', False)
            instance.amino_acid_feature_type = config.get('amino_acid_feature_type', 'labels')
            instance.continuous = config.get('continuous', True)

            instance.node_embedding_dim = node_embedding_dim
            instance.cache_dir = os.path.dirname(cache_file)

            # Load topology for amino acid encoding
            instance.topology = md.load_topology(instance.topology_file)

            print(f"Successfully created dataset from cache: {instance.n_frames} frames, {instance.n_atoms} atoms")
            return instance
        except Exception as e:
            raise RuntimeError(f"Error loading dataset from cache: {str(e)}")

    def precompute_graphs(self, max_graphs: int = None):
        """
        Precompute all graphs to speed up data loading.

        Parameters
        ----------
        max_graphs : int, optional
            Maximum number of graphs to precompute (None for all)
        """
        print("Precomputing graphs...")

        num_graphs = self.n_frames
        if max_graphs is not None and max_graphs < num_graphs:
            num_graphs = max_graphs
            print(f"Precomputing {num_graphs} graphs (limited by max_graphs)")
        else:
            print(f"Precomputing all {num_graphs} graphs")

        self.graphs = []

        for idx in tqdm(range(num_graphs), desc="Creating graphs", unit="graph"):
            graph = self._create_graph_from_frame(idx)
            self.graphs.append(graph)

        print(f"Precomputed {len(self.graphs)} graphs")

        self._original_getitem = self.__getitem__

        def new_getitem(idx):
            t0_idx = self.t0_indices[idx]
            t1_idx = self.t1_indices[idx]

            if t0_idx < len(self.graphs) and t1_idx < len(self.graphs):
                return self.graphs[t0_idx], self.graphs[t1_idx]
            else:
                return self._create_graph_from_frame(t0_idx), self._create_graph_from_frame(t1_idx)

        self.__getitem__ = new_getitem.__get__(self)

    def get_frames_dataset(self, return_pairs: bool = False):
        """
        Create a dataset that returns individual frames instead of time-lagged pairs.

        Uses the instance's use_amino_acid_encoding setting.

        Parameters
        ----------
        return_pairs : bool, default=False
            If True, return time-lagged pairs
            If False, return individual frames

        Returns
        -------
        VAMPNetFramesDataset
            Dataset returning individual frames
        """
        parent = self

        class VAMPNetFramesDataset(torch.utils.data.Dataset):
            def __init__(self, parent_dataset, return_pairs=False):
                self.parent = parent_dataset
                self.return_pairs = return_pairs
                self.n_samples = len(parent_dataset.t0_indices) if return_pairs else parent_dataset.n_frames

            def __len__(self):
                return self.n_samples

            def __getitem__(self, idx):
                if self.return_pairs:
                    return self.parent.__getitem__(idx)
                else:
                    return self.parent._create_graph_from_frame(idx)

        return VAMPNetFramesDataset(parent, return_pairs=return_pairs)

    def get_frames_dataset_with_encoding(self, return_pairs: bool = False, use_amino_acid_encoding: bool = False):
        """
        Create a dataset that returns individual frames with explicit encoding control.

        Parameters
        ----------
        return_pairs : bool, default=False
            If True, return time-lagged pairs
            If False, return individual frames
        use_amino_acid_encoding : bool, default=False
            Override the encoding type for this dataset

        Returns
        -------
        VAMPNetFramesDataset
            Dataset returning individual frames with specified encoding
        """
        parent = self

        class VAMPNetFramesDataset(torch.utils.data.Dataset):
            def __init__(self, parent_dataset, return_pairs, use_aa_encoding):
                self.parent = parent_dataset
                self.return_pairs = return_pairs
                self.use_aa_encoding = use_aa_encoding
                self.n_samples = len(parent_dataset.t0_indices) if return_pairs else parent_dataset.n_frames

            def __len__(self):
                return self.n_samples

            def __getitem__(self, idx):
                if self.return_pairs:
                    t0_idx = self.parent.t0_indices[idx]
                    t1_idx = self.parent.t1_indices[idx]
                    graph_t0 = self.parent._create_graph_from_frame(t0_idx, use_amino_acid_encoding=self.use_aa_encoding)
                    graph_t1 = self.parent._create_graph_from_frame(t1_idx, use_amino_acid_encoding=self.use_aa_encoding)
                    return graph_t0, graph_t1
                else:
                    return self.parent._create_graph_from_frame(idx, use_amino_acid_encoding=self.use_aa_encoding)

        return VAMPNetFramesDataset(parent, return_pairs, use_amino_acid_encoding)

    # Backward compatibility alias
    def get_AA_frames(self, return_pairs: bool = False):
        """
        Create a dataset with amino acid encoding (backward compatibility).

        This is equivalent to get_frames_dataset_with_encoding(return_pairs, use_amino_acid_encoding=True).

        Parameters
        ----------
        return_pairs : bool, default=False
            If True, return time-lagged pairs

        Returns
        -------
        VAMPNetFramesDataset
            Dataset with amino acid encoded node features
        """
        return self.get_frames_dataset_with_encoding(return_pairs=return_pairs, use_amino_acid_encoding=True)
