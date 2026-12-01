"""
Ragged per-frame array storage for analysis artifacts.

``analyze_vampnet_outputs`` produces one edge-attention array and one
edge-index array per frame.  These used to be written as one ``.npy`` file per
frame (``edge_attentions/attention_NNNNN.npy`` and
``edge_indices/edge_indices_NNNNN.npy``), i.e. ~2 files per frame and ~100k
files per seed -- painful on inode/metadata-bound shared filesystems, and the
``:05d`` naming stopped sorting correctly above 99,999 frames.

They are now written as one compressed container per artifact
(``edge_attentions.npz``, ``edge_indices.npz``) in a ragged layout:

``values``
    All present per-frame arrays concatenated along ``axis``
    (0 for attentions of shape ``(E, ...)``, 1 for edge indices of shape
    ``(2, E)``).
``offsets``
    ``int64`` array of length ``n_frames + 1``; frame ``i`` occupies
    ``values[offsets[i]:offsets[i+1]]`` along ``axis``.
``present``
    ``bool`` array of length ``n_frames``; False where the frame had no array
    (``None``, e.g. encoders without attention), distinguishing it from a
    present-but-empty array.
``axis``, ``format_version``
    Scalars describing the layout.

``load_edge_artifacts`` reads the new containers and falls back to the old
per-file directories, so analysis runs written before this change still load.

This module only depends on numpy.
"""

import os
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

RAGGED_FORMAT_VERSION = 1

EDGE_ATTENTIONS_FILE = 'edge_attentions.npz'
EDGE_INDICES_FILE = 'edge_indices.npz'

# Legacy per-frame layout (written by analyze_vampnet_outputs before W5)
LEGACY_ATTENTION_DIR = 'edge_attentions'
LEGACY_INDICES_DIR = 'edge_indices'
_LEGACY_ATTENTION_RE = re.compile(r'^attention_(\d+)\.npy$')
_LEGACY_INDICES_RE = re.compile(r'^edge_indices_(\d+)\.npy$')


def _to_numpy(arr):
    """Convert a torch tensor (or array-like) to a numpy array; keep None."""
    if arr is None:
        return None
    if hasattr(arr, 'detach'):
        arr = arr.detach()
    if hasattr(arr, 'cpu'):
        arr = arr.cpu()
    if hasattr(arr, 'numpy'):
        return arr.numpy()
    return np.asarray(arr)


def save_ragged(path: str, arrays: Sequence, axis: int = 0) -> None:
    """
    Save a sequence of per-frame arrays (entries may be None) as one
    compressed ``.npz`` container with a values+offsets ragged layout.

    All present arrays must have the same ndim and agree on every dimension
    except ``axis``.  The file is written atomically (temp file + rename).

    Parameters
    ----------
    path : str
        Output path; written exactly as given (``.npz`` is not appended).
    arrays : sequence of array-like or None
        One entry per frame.
    axis : int
        Axis along which frames are concatenated.
    """
    n = len(arrays)
    present = np.zeros(n, dtype=bool)
    offsets = np.zeros(n + 1, dtype=np.int64)
    chunks = []
    ref_shape = None
    ndim_axis = None

    for i, a in enumerate(arrays):
        a = _to_numpy(a)
        length = 0
        if a is not None:
            if a.ndim == 0:
                raise ValueError(f"frame {i}: 0-d arrays cannot be stored raggedly")
            ax = axis if axis >= 0 else a.ndim + axis
            if not 0 <= ax < a.ndim:
                raise ValueError(f"frame {i}: axis {axis} out of range for shape {a.shape}")
            other = a.shape[:ax] + a.shape[ax + 1:]
            if ref_shape is None:
                ref_shape, ndim_axis = (a.ndim, other), ax
            elif (a.ndim, other) != ref_shape:
                raise ValueError(
                    f"frame {i}: shape {a.shape} is incompatible with earlier frames "
                    f"(all frames must agree on every axis except {axis})")
            present[i] = True
            length = a.shape[ax]
            chunks.append(a)
        offsets[i + 1] = offsets[i] + length

    if chunks:
        values = np.concatenate(chunks, axis=ndim_axis)
        stored_axis = ndim_axis
    else:
        values = np.zeros((0,), dtype=np.float32)
        stored_axis = 0

    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        np.savez_compressed(
            fh,
            values=values,
            offsets=offsets,
            present=present,
            axis=np.int64(stored_axis),
            format_version=np.int64(RAGGED_FORMAT_VERSION),
        )
    os.replace(tmp, path)


def load_ragged(path: str) -> List[Optional[np.ndarray]]:
    """
    Load a container written by :func:`save_ragged`.

    Returns
    -------
    list
        One entry per frame: a numpy array, or None where the frame had none.
    """
    with np.load(path, allow_pickle=False) as data:
        version = int(data['format_version']) if 'format_version' in data.files else 1
        if version > RAGGED_FORMAT_VERSION:
            raise ValueError(f"{path}: ragged format version {version} is newer than "
                             f"this reader ({RAGGED_FORMAT_VERSION})")
        values = data['values']
        offsets = data['offsets']
        present = data['present']
        axis = int(data['axis'])

    out: List[Optional[np.ndarray]] = []
    index = [slice(None)] * values.ndim
    for i in range(len(present)):
        if not present[i]:
            out.append(None)
            continue
        index[axis] = slice(int(offsets[i]), int(offsets[i + 1]))
        out.append(values[tuple(index)])
    return out


def _load_legacy_dir(directory: str, pattern) -> dict:
    """Read an old per-frame directory into {frame_number: array}."""
    frames = {}
    for fname in os.listdir(directory):
        m = pattern.match(fname)
        if m:
            frames[int(m.group(1))] = np.load(os.path.join(directory, fname))
    return frames


def save_edge_artifacts(save_folder: str, edge_attentions: Sequence,
                        edge_indices: Sequence) -> Tuple[str, str]:
    """
    Write per-frame edge attentions and edge indices as two ragged containers.

    Returns
    -------
    tuple of str
        Paths of the attention and index containers.
    """
    att_path = os.path.join(save_folder, EDGE_ATTENTIONS_FILE)
    idx_path = os.path.join(save_folder, EDGE_INDICES_FILE)
    save_ragged(att_path, edge_attentions, axis=0)
    save_ragged(idx_path, edge_indices, axis=1)
    return att_path, idx_path


def _fit_length(frames: list, n_frames: Optional[int]) -> list:
    if n_frames is None:
        return frames
    if len(frames) >= n_frames:
        return frames[:n_frames]
    return frames + [None] * (n_frames - len(frames))


def load_edge_artifacts(analysis_dir: str, n_frames: Optional[int] = None
                        ) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """
    Load per-frame edge attentions and edge indices from an analysis directory.

    Reads the ragged containers (``edge_attentions.npz`` / ``edge_indices.npz``)
    when present and otherwise falls back to the legacy per-frame layout
    (``edge_attentions/attention_NNNNN.npy``, ``edge_indices/edge_indices_NNNNN.npy``).
    Frame numbers in legacy names are parsed as integers, so names past
    99,999 frames (more than five digits) are placed correctly.

    Parameters
    ----------
    analysis_dir : str
        Directory that ``analyze_vampnet_outputs`` wrote to.
    n_frames : int, optional
        If given, both lists are truncated / padded with None to this length.
        Otherwise their length is taken from the data.

    Returns
    -------
    tuple of (list, list)
        (edge_attentions, edge_indices); entries are numpy arrays or None.
        Both empty lists if nothing is found and ``n_frames`` is None.
    """
    results = []
    for container, legacy_dir, pattern in (
            (EDGE_ATTENTIONS_FILE, LEGACY_ATTENTION_DIR, _LEGACY_ATTENTION_RE),
            (EDGE_INDICES_FILE, LEGACY_INDICES_DIR, _LEGACY_INDICES_RE)):
        container_path = os.path.join(analysis_dir, container)
        legacy_path = os.path.join(analysis_dir, legacy_dir)
        if os.path.isfile(container_path):
            frames = load_ragged(container_path)
        elif os.path.isdir(legacy_path):
            by_frame = _load_legacy_dir(legacy_path, pattern)
            length = (max(by_frame) + 1) if by_frame else 0
            if n_frames is not None:
                length = n_frames
            frames = [None] * length
            for k, arr in by_frame.items():
                if k < length:
                    frames[k] = arr
        else:
            frames = []
        results.append(frames)

    att, idx = results
    if n_frames is None:
        length = max(len(att), len(idx))
        return _fit_length(att, length), _fit_length(idx, length)
    return _fit_length(att, n_frames), _fit_length(idx, n_frames)
