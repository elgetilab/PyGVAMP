"""
Time-contiguous frame selection for kinetic analysis.

Transition matrices, implied timescales (ITS) and Chapman-Kolmogorov (CK)
tests pair frame t with frame t + lag. That is only meaningful when the rows
being paired really are ``lag`` frames apart in simulation time.

Two things used to break that:

1. **Random-frame subsampling.** Analysis caps inference at
   ``analysis_max_frames`` (default 50k) to bound memory. It used to draw
   that many frames uniformly at random, so consecutive rows were on average
   ``n_frames / 50k`` frames apart (~21 frames on Trp-cage, ~295 on NTL9)
   while ITS/CK still treated them as one frame apart. Every timescale from a
   system larger than the cap was off by that factor. Populations were fine.
2. **Trajectory seams.** With ``continuous=False`` (independent
   trajectories, e.g. Abeta42's 5119 short runs), transitions were still
   counted across the boundary from one trajectory into the next.

The fix: analyse a set of contiguous *segments*. Large datasets are
subsampled as contiguous blocks that each fit inside one trajectory, and
every kinetic estimator pairs frames only within a segment.
"""

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np


def trajectory_segments(n_frames: int,
                        boundaries: Optional[Sequence[int]],
                        continuous: bool) -> List[Tuple[int, int]]:
    """Return the [start, end) frame ranges that are time-contiguous.

    ``boundaries`` is the dataset's ``trajectory_boundaries`` (start index of
    each trajectory plus the final frame count). With ``continuous=True`` the
    files are treated as one continuous trajectory (e.g. DESRES chunks), so
    the whole dataset is a single segment.
    """
    if continuous or not boundaries or len(boundaries) < 2:
        return [(0, int(n_frames))]
    edges = [int(b) for b in boundaries]
    if edges[-1] != n_frames:
        edges = edges + [int(n_frames)]
    return [(s, e) for s, e in zip(edges[:-1], edges[1:]) if e > s]


def block_frames_for_lag(max_lag_frames: int, margin: int = 2, minimum: int = 1000) -> int:
    """Block length that keeps the longest lag an estimator needs well inside a block.

    An estimator at lag L uses ``block - L`` pairs per block, so a block of
    ``margin * L`` keeps at least ``(margin-1)/margin`` of each block usable
    at the longest lag.
    """
    return max(int(minimum), int(margin) * max(int(max_lag_frames), 1))


def contiguous_block_subsample(segments: Sequence[Tuple[int, int]],
                               max_frames: int,
                               block_frames: int,
                               seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Choose up to ``max_frames`` frames as contiguous blocks.

    Each segment is tiled into consecutive windows of ``block_frames``
    (a shorter final window is kept). Windows are drawn at random (seeded, so
    the training-phase and analysis-phase subsamples agree) until the frame
    budget is full, then sorted, and windows that touch inside the same
    segment are merged back into one longer block.

    Returns
    -------
    indices : np.ndarray
        Sorted frame indices to analyse.
    segment_lengths : list[int]
        Lengths of the contiguous runs in ``indices``, in order. Kinetic
        estimators must only pair frames inside one run.
    """
    total = sum(e - s for s, e in segments)
    if total <= max_frames:
        indices = np.concatenate([np.arange(s, e) for s, e in segments]) if segments \
            else np.zeros(0, dtype=np.int64)
        return indices.astype(np.int64), [e - s for s, e in segments]

    block_frames = max(1, min(int(block_frames), int(max_frames)))
    windows = []  # (segment_id, start, end)
    for seg_id, (s, e) in enumerate(segments):
        for w0 in range(s, e, block_frames):
            windows.append((seg_id, w0, min(w0 + block_frames, e)))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(windows))
    chosen, used = [], 0
    for i in order:
        seg_id, w0, w1 = windows[i]
        # The window that would overflow the budget is truncated to fit, so
        # exactly max_frames are analysed (a shorter run is still contiguous).
        w1 = min(w1, w0 + (max_frames - used))
        chosen.append((seg_id, w0, w1))
        used += w1 - w0
        if used == max_frames:
            break
    chosen.sort(key=lambda w: w[1])

    runs = []  # merged [seg_id, start, end]
    for seg_id, w0, w1 in chosen:
        if runs and runs[-1][0] == seg_id and runs[-1][2] == w0:
            runs[-1][2] = w1
        else:
            runs.append([seg_id, w0, w1])

    indices = np.concatenate([np.arange(w0, w1) for _, w0, w1 in runs]).astype(np.int64)
    return indices, [w1 - w0 for _, w0, w1 in runs]


def split_segments(probs: Union[np.ndarray, List[np.ndarray]],
                   segment_lengths: Optional[Sequence[int]] = None) -> List[np.ndarray]:
    """Split a frame-ordered array into its contiguous segments.

    ``segment_lengths=None`` means the whole array is one contiguous segment
    (the historical behaviour). A list is passed through unchanged.
    """
    if isinstance(probs, list):
        return probs
    if segment_lengths is None:
        return [probs]
    lengths = [int(n) for n in segment_lengths]
    if sum(lengths) != len(probs):
        raise ValueError(f"segment_lengths sum to {sum(lengths)} but probs has {len(probs)} frames")
    return np.split(probs, np.cumsum(lengths)[:-1]) if lengths else [probs[:0]]


SEGMENTS_FILENAME = 'segment_lengths.npy'


def save_segment_lengths(analysis_dir: str, segment_lengths: Sequence[int]) -> str:
    """Persist the contiguous-run lengths next to ``transformed_traj.npz``.

    Anything that later reloads the saved probabilities (interactive report,
    for_publication/paper_analysis.py) needs these to recompute kinetics.
    """
    import os
    path = os.path.join(analysis_dir, SEGMENTS_FILENAME)
    np.save(path, np.asarray(list(segment_lengths), dtype=np.int64))
    return path


def load_segment_lengths(analysis_dir, n_frames: int) -> Optional[List[int]]:
    """Load saved run lengths; None if absent (pre-fix runs) or inconsistent.

    None makes every estimator fall back to treating the frames as one
    contiguous trajectory, which is only correct if the analysis was not
    subsampled. Callers should say so when they get None for a large run.
    """
    import os
    path = os.path.join(str(analysis_dir), SEGMENTS_FILENAME)
    if not os.path.isfile(path):
        return None
    lengths = [int(n) for n in np.load(path)]
    if sum(lengths) != n_frames:
        print(f"Warning: {path} covers {sum(lengths)} frames but probs has {n_frames}; ignoring it")
        return None
    return lengths


KINETICS_FILENAME = 'kinetics_probs.npz'


def save_kinetics_probs(analysis_dir: str, probs: np.ndarray,
                        segment_lengths: Sequence[int]) -> str:
    """Persist the state probabilities the kinetics were computed from.

    Analysis runs a cheap probs-only inference pass over every frame for the
    transition matrix, ITS and CK, separate from the (capped) frames used for
    attention, embeddings and structures (``transformed_traj.npz``). Anything
    that recomputes kinetics later should load this file, not
    ``transformed_traj.npz``.
    """
    import os
    path = os.path.join(analysis_dir, KINETICS_FILENAME)
    np.savez_compressed(path, probs=np.asarray(probs, dtype=np.float32),
                        segment_lengths=np.asarray(list(segment_lengths), dtype=np.int64))
    return path


def load_kinetics_probs(analysis_dir) -> Optional[Tuple[np.ndarray, List[int]]]:
    """(probs, segment_lengths) from ``kinetics_probs.npz``; None if absent or inconsistent."""
    import os
    path = os.path.join(str(analysis_dir), KINETICS_FILENAME)
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        probs = f['probs']
        lengths = [int(n) for n in f['segment_lengths']]
    if sum(lengths) != len(probs):
        print(f"Warning: {path} is inconsistent ({sum(lengths)} vs {len(probs)} frames); ignoring it")
        return None
    return probs, lengths


def load_probs_for_kinetics(analysis_dir) -> Optional[Tuple[np.ndarray, Optional[List[int]]]]:
    """Best available probabilities for recomputing kinetics from a saved run.

    Prefers ``kinetics_probs.npz`` (all frames). Falls back to
    ``transformed_traj.npz`` plus ``segment_lengths.npy`` (the capped
    contiguous blocks, runs from before full-frame kinetics), then to
    ``transformed_traj.npz`` alone (segment_lengths None: only correct if the
    analysis was never subsampled). None if no probabilities are saved.
    """
    import os
    kin = load_kinetics_probs(analysis_dir)
    if kin is not None:
        return kin
    path = os.path.join(str(analysis_dir), 'transformed_traj.npz')
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        probs = f[f.files[0]]
    return probs, load_segment_lengths(analysis_dir, len(probs))
