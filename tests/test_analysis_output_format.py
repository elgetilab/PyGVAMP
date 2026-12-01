"""
W5 -- analysis output format and size.

analyze_vampnet_outputs used to write one .npy per frame for edge attentions
and edge indices (~100k files per seed).  It now writes one compressed ragged
container per artifact (pygv/utils/ragged_io.py).  These tests pin:

- round trip of the ragged container (None frames, empty frames, 2-D values,
  edge-index layout (2, E), dtypes);
- analyze_vampnet_outputs output round-trips through load_edge_artifacts;
- an analysis directory stays well under 100 files for > 100 frames;
- the legacy per-file layout still loads, including frame numbers past 99,999
  (the old ``:05d`` names stop zero-padding consistently there).
"""

import os

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from tests.test_analysis import SyntheticFramesDataset, mock_model, device  # noqa: F401


def _count_files(root):
    return sum(len(files) for _, _, files in os.walk(root))


def _assert_frames_equal(got, expected):
    assert len(got) == len(expected)
    for i, (g, e) in enumerate(zip(got, expected)):
        if e is None:
            assert g is None, f"frame {i}: expected None"
        else:
            assert g is not None, f"frame {i}: got None"
            e = np.asarray(e)
            assert g.shape == e.shape, f"frame {i}: {g.shape} != {e.shape}"
            assert g.dtype == e.dtype, f"frame {i}: {g.dtype} != {e.dtype}"
            np.testing.assert_array_equal(g, e)


# ---------------------------------------------------------------------------
# Ragged container round trip
# ---------------------------------------------------------------------------

class TestRaggedRoundTrip:

    def test_attention_like_axis0(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged, load_ragged
        rng = np.random.default_rng(0)
        frames = [rng.random(n).astype(np.float32) for n in (5, 0, 7)]
        frames.insert(1, None)          # missing frame between present ones
        frames.append(None)             # trailing missing frame
        path = str(tmp_path / 'att.npz')
        save_ragged(path, frames, axis=0)
        _assert_frames_equal(load_ragged(path), frames)

    def test_multihead_attention_axis0(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged, load_ragged
        rng = np.random.default_rng(1)
        frames = [rng.random((n, 4)) for n in (3, 9, 1)]
        path = str(tmp_path / 'att2d.npz')
        save_ragged(path, frames, axis=0)
        _assert_frames_equal(load_ragged(path), frames)

    def test_edge_index_like_axis1(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged, load_ragged
        rng = np.random.default_rng(2)
        frames = [rng.integers(0, 50, size=(2, n), dtype=np.int64) for n in (12, 0, 30)]
        path = str(tmp_path / 'idx.npz')
        save_ragged(path, frames, axis=1)
        _assert_frames_equal(load_ragged(path), frames)

    def test_all_none(self, tmp_path):
        """PaiNN and other attention-free encoders give all-None lists."""
        from pygv.utils.ragged_io import save_ragged, load_ragged
        path = str(tmp_path / 'none.npz')
        save_ragged(path, [None] * 6, axis=0)
        assert load_ragged(path) == [None] * 6

    def test_empty_sequence(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged, load_ragged
        path = str(tmp_path / 'empty.npz')
        save_ragged(path, [], axis=0)
        assert load_ragged(path) == []

    def test_torch_tensors_accepted(self, tmp_path):
        """return_tensors=True hands tensors to the writer."""
        from pygv.utils.ragged_io import save_ragged, load_ragged
        frames = [torch.arange(4, dtype=torch.float32), None, torch.ones(2)]
        path = str(tmp_path / 't.npz')
        save_ragged(path, frames, axis=0)
        _assert_frames_equal(load_ragged(path),
                             [f.numpy() if f is not None else None for f in frames])

    def test_inconsistent_shapes_rejected(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged
        with pytest.raises(ValueError):
            save_ragged(str(tmp_path / 'bad.npz'), [np.zeros((3, 2)), np.zeros((3, 5))], axis=0)

    def test_written_path_exact_and_compressed(self, tmp_path):
        from pygv.utils.ragged_io import save_ragged
        path = str(tmp_path / 'exact.npz')
        save_ragged(path, [np.zeros(1000, dtype=np.float32)] * 20, axis=0)
        assert os.listdir(tmp_path) == ['exact.npz']     # no temp file left, no .npz.npz
        # 20k zeros compress to far below their raw 80 kB
        assert os.path.getsize(path) < 20_000


# ---------------------------------------------------------------------------
# analyze_vampnet_outputs writes the new layout
# ---------------------------------------------------------------------------

class TestAnalyzeOutputsLayout:

    def _run(self, mock_model, device, tmpdir, n_samples):
        from pygv.utils.analysis import analyze_vampnet_outputs
        ds = SyntheticFramesDataset(n_samples=n_samples, num_nodes=10)
        loader = DataLoader(ds, batch_size=16, shuffle=False)
        return analyze_vampnet_outputs(model=mock_model, data_loader=loader,
                                       save_folder=str(tmpdir), batch_size=16,
                                       device=device, return_tensors=False)

    def test_round_trip_through_disk(self, mock_model, device, tmp_path):
        from pygv.utils.ragged_io import load_edge_artifacts
        probs, _, att, idx = self._run(mock_model, device, tmp_path, n_samples=37)
        assert os.path.isfile(tmp_path / 'edge_attentions.npz')
        assert os.path.isfile(tmp_path / 'edge_indices.npz')
        att_l, idx_l = load_edge_artifacts(str(tmp_path), n_frames=len(probs))
        _assert_frames_equal(att_l, att)
        _assert_frames_equal(idx_l, idx)
        # And the per-frame edge index shape is still (2, E)
        assert idx_l[0].shape[0] == 2 and idx_l[0].shape[1] == att_l[0].shape[0]

    def test_analysis_dir_has_fewer_than_100_files(self, mock_model, device, tmp_path):
        """150 frames used to produce 300 per-frame .npy files."""
        self._run(mock_model, device, tmp_path, n_samples=150)
        n_files = _count_files(str(tmp_path))
        assert n_files < 100, f"{n_files} files in analysis dir"
        assert not os.path.isdir(tmp_path / 'edge_attentions')
        assert not os.path.isdir(tmp_path / 'edge_indices')

    def test_interactive_report_loader_reads_new_layout(self, mock_model, device, tmp_path):
        from pygv.utils.interactive_report import _load_analysis_artifacts
        probs, _, att, idx = self._run(mock_model, device, tmp_path, n_samples=20)
        p, e, att_l, idx_l = _load_analysis_artifacts(str(tmp_path))
        assert p.shape == probs.shape
        _assert_frames_equal(att_l, att)
        _assert_frames_equal(idx_l, idx)


# ---------------------------------------------------------------------------
# Backwards compatibility with the legacy per-file layout
# ---------------------------------------------------------------------------

def _write_legacy(analysis_dir, atts, idxs, name_fmt='{:05d}'):
    att_dir = os.path.join(analysis_dir, 'edge_attentions')
    idx_dir = os.path.join(analysis_dir, 'edge_indices')
    os.makedirs(att_dir, exist_ok=True)
    os.makedirs(idx_dir, exist_ok=True)
    for i, a in atts.items():
        np.save(os.path.join(att_dir, f'attention_{name_fmt.format(i)}.npy'), a)
    for i, x in idxs.items():
        np.save(os.path.join(idx_dir, f'edge_indices_{name_fmt.format(i)}.npy'), x)


class TestLegacyLayout:

    def test_old_layout_still_loads(self, tmp_path):
        from pygv.utils.ragged_io import load_edge_artifacts
        rng = np.random.default_rng(3)
        n = 8
        atts = {i: rng.random(6).astype(np.float32) for i in range(n) if i != 4}
        idxs = {i: rng.integers(0, 10, (2, 6)) for i in range(n) if i != 4}
        _write_legacy(str(tmp_path), atts, idxs)

        att_l, idx_l = load_edge_artifacts(str(tmp_path), n_frames=n)
        _assert_frames_equal(att_l, [atts.get(i) for i in range(n)])
        _assert_frames_equal(idx_l, [idxs.get(i) for i in range(n)])

        # Without n_frames the length comes from the highest frame number
        att_l2, _ = load_edge_artifacts(str(tmp_path))
        assert len(att_l2) == n

    def test_old_layout_beyond_99999_frames(self, tmp_path):
        """f'{i:05d}' gives 6-digit names past 99,999; they must land at their
        own index, not be dropped or misordered."""
        from pygv.utils.ragged_io import load_edge_artifacts
        a_lo = np.array([1.0], dtype=np.float32)
        a_hi = np.array([2.0], dtype=np.float32)
        _write_legacy(str(tmp_path), {99_999: a_lo, 100_000: a_hi},
                      {99_999: np.zeros((2, 1), int), 100_000: np.ones((2, 1), int)})
        att_l, idx_l = load_edge_artifacts(str(tmp_path))
        assert len(att_l) == 100_001
        np.testing.assert_array_equal(att_l[99_999], a_lo)
        np.testing.assert_array_equal(att_l[100_000], a_hi)
        np.testing.assert_array_equal(idx_l[100_000], np.ones((2, 1), int))
        assert att_l[0] is None

    def test_interactive_report_loader_reads_old_layout(self, tmp_path):
        from pygv.utils.interactive_report import _load_analysis_artifacts
        rng = np.random.default_rng(4)
        n = 5
        np.savez(str(tmp_path / 'transformed_traj.npz'), rng.random((n, 3)))
        np.savez(str(tmp_path / 'embeddings.npz'), rng.random((n, 4)))
        atts = {i: rng.random(3).astype(np.float32) for i in range(n)}
        idxs = {i: rng.integers(0, 4, (2, 3)) for i in range(n)}
        _write_legacy(str(tmp_path), atts, idxs)
        _, _, att_l, idx_l = _load_analysis_artifacts(str(tmp_path))
        _assert_frames_equal(att_l, [atts[i] for i in range(n)])
        _assert_frames_equal(idx_l, [idxs[i] for i in range(n)])

    def test_new_container_preferred_over_stale_legacy_dirs(self, tmp_path):
        """Re-analysing into a directory that still has old per-file output
        must read the new container, not the stale files."""
        from pygv.utils.ragged_io import load_edge_artifacts, save_edge_artifacts
        _write_legacy(str(tmp_path), {0: np.array([9.0], np.float32)},
                      {0: np.zeros((2, 1), int)})
        fresh_att = [np.array([1.0, 2.0], np.float32)]
        fresh_idx = [np.array([[0, 1], [1, 0]])]
        save_edge_artifacts(str(tmp_path), fresh_att, fresh_idx)
        att_l, idx_l = load_edge_artifacts(str(tmp_path), n_frames=1)
        _assert_frames_equal(att_l, fresh_att)
        _assert_frames_equal(idx_l, fresh_idx)
