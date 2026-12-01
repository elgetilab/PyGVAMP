"""
Unit tests for the interactive HTML report generation module.

Tests cover:
- reduce_embeddings_to_2d: shape, UMAP/t-SNE paths, edge cases
- aggregate_edge_attention_to_residue: shape, None handling, correctness
- generate_interactive_report: pygviz missing guard, orchestration
- subsample_frames: shape, distribution preservation, passthrough
- generate_merged_interactive_report: mock experiment dir, merged HTML
"""

import os
import pytest
import numpy as np
from unittest.mock import patch, MagicMock


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def seed():
    np.random.seed(42)
    return 42


@pytest.fixture
def sample_embeddings_high_dim():
    """50 frames, 16-dim embeddings."""
    return np.random.randn(50, 16).astype(np.float32)


@pytest.fixture
def sample_embeddings_2d():
    """50 frames, already 2D."""
    return np.random.randn(50, 2).astype(np.float32)


@pytest.fixture
def sample_probs():
    """50 frames, 3 states — rows sum to 1."""
    raw = np.random.rand(50, 3).astype(np.float32)
    return raw / raw.sum(axis=1, keepdims=True)


@pytest.fixture
def sample_edge_data():
    """Consistent per-frame edge attentions and indices for 10 nodes."""
    n_frames = 50
    n_nodes = 10
    n_edges = 20

    edge_attentions = []
    edge_indices = []
    for _ in range(n_frames):
        sources = np.random.randint(0, n_nodes, size=n_edges)
        targets = np.random.randint(0, n_nodes, size=n_edges)
        idx = np.stack([sources, targets], axis=0)
        att = np.random.rand(n_edges).astype(np.float32)
        edge_attentions.append(att)
        edge_indices.append(idx)

    return edge_attentions, edge_indices, n_nodes


# ============================================================================
# Tests for reduce_embeddings_to_2d
# ============================================================================

class TestReduceEmbeddingsTo2d:

    def test_output_shape(self, sample_embeddings_high_dim, seed):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        result = reduce_embeddings_to_2d(sample_embeddings_high_dim, method='tsne')
        assert result.shape == (50, 2)

    def test_passthrough_2d(self, sample_embeddings_2d):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        result = reduce_embeddings_to_2d(sample_embeddings_2d)
        np.testing.assert_array_equal(result, sample_embeddings_2d)

    def test_tsne_fallback_when_umap_missing(self, sample_embeddings_high_dim, seed):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        with patch.dict('sys.modules', {'umap': None}):
            result = reduce_embeddings_to_2d(sample_embeddings_high_dim, method='umap')
            assert result.shape == (50, 2)

    def test_tsne_explicit(self, sample_embeddings_high_dim, seed):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        result = reduce_embeddings_to_2d(sample_embeddings_high_dim, method='tsne')
        assert result.shape == (50, 2)

    def test_invalid_input_1d(self):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        with pytest.raises(ValueError, match="Expected 2D"):
            reduce_embeddings_to_2d(np.array([1, 2, 3]))

    def test_small_dataset(self, seed):
        """5 samples — perplexity must adapt."""
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        small = np.random.randn(5, 8).astype(np.float32)
        result = reduce_embeddings_to_2d(small, method='tsne')
        assert result.shape == (5, 2)

    def test_no_nans_in_output(self, sample_embeddings_high_dim, seed):
        from pygv.utils.interactive_report import reduce_embeddings_to_2d
        result = reduce_embeddings_to_2d(sample_embeddings_high_dim, method='tsne')
        assert not np.any(np.isnan(result))


# ============================================================================
# Tests for aggregate_edge_attention_to_residue
# ============================================================================

class TestAggregateEdgeAttentionToResidue:

    def test_output_shape(self, sample_edge_data):
        from pygv.utils.interactive_report import aggregate_edge_attention_to_residue
        att, idx, n_nodes = sample_edge_data
        result = aggregate_edge_attention_to_residue(att, idx, n_nodes)
        assert result.shape == (len(att), n_nodes)

    def test_none_entries_produce_zeros(self):
        from pygv.utils.interactive_report import aggregate_edge_attention_to_residue
        att = [None, None, None]
        idx = [None, None, None]
        result = aggregate_edge_attention_to_residue(att, idx, n_nodes=5)
        assert result.shape == (3, 5)
        np.testing.assert_array_equal(result, 0.0)

    def test_mixed_none_and_valid(self):
        from pygv.utils.interactive_report import aggregate_edge_attention_to_residue
        edge_idx = np.array([[0, 1], [1, 0]])  # 2 edges: 0->1, 1->0
        edge_att = np.array([0.8, 0.2], dtype=np.float32)
        att = [None, edge_att, None]
        idx = [None, edge_idx, None]
        result = aggregate_edge_attention_to_residue(att, idx, n_nodes=3)
        assert result.shape == (3, 3)
        # Frame 0 and 2: all zeros
        np.testing.assert_array_equal(result[0], 0.0)
        np.testing.assert_array_equal(result[2], 0.0)
        # Frame 1: node 1 receives edge 0->1 with att 0.8, node 0 receives 1->0 with att 0.2
        assert result[1, 0] == pytest.approx(0.2, abs=1e-5)
        assert result[1, 1] == pytest.approx(0.8, abs=1e-5)
        assert result[1, 2] == pytest.approx(0.0)

    def test_multiple_edges_to_same_target_averaged(self):
        from pygv.utils.interactive_report import aggregate_edge_attention_to_residue
        # 3 edges all pointing to node 0
        edge_idx = np.array([[1, 2, 3], [0, 0, 0]])
        edge_att = np.array([0.3, 0.6, 0.9], dtype=np.float32)
        result = aggregate_edge_attention_to_residue([edge_att], [edge_idx], n_nodes=4)
        expected_mean = (0.3 + 0.6 + 0.9) / 3.0
        assert result[0, 0] == pytest.approx(expected_mean, abs=1e-5)

    def test_single_frame_single_edge(self):
        from pygv.utils.interactive_report import aggregate_edge_attention_to_residue
        edge_idx = np.array([[0], [1]])
        edge_att = np.array([0.5], dtype=np.float32)
        result = aggregate_edge_attention_to_residue([edge_att], [edge_idx], n_nodes=2)
        assert result.shape == (1, 2)
        assert result[0, 0] == pytest.approx(0.0)
        assert result[0, 1] == pytest.approx(0.5, abs=1e-5)


# ============================================================================
# Tests for generate_interactive_report
# ============================================================================

class TestGenerateInteractiveReport:

    def test_returns_none_when_pygviz_missing(self, sample_probs, sample_embeddings_2d, sample_edge_data, tmp_path):
        from pygv.utils.interactive_report import generate_interactive_report
        att, idx, n_nodes = sample_edge_data
        with patch.dict('sys.modules', {'pygv.visualization': None}):
            result = generate_interactive_report(
                probs=sample_probs,
                embeddings=sample_embeddings_2d,
                edge_attentions=att,
                edge_indices=idx,
                topology_file="dummy.pdb",
                save_dir=str(tmp_path),
                n_nodes=n_nodes,
            )
            assert result is None

    def test_calls_visualizer_and_returns_path(self, sample_probs, sample_embeddings_2d, sample_edge_data, tmp_path):
        from pygv.utils.interactive_report import generate_interactive_report

        att, idx, n_nodes = sample_edge_data

        mock_viz_instance = MagicMock()
        mock_viz_class = MagicMock(return_value=mock_viz_instance)

        with patch('pygv.utils.interactive_report.reduce_embeddings_to_2d', return_value=sample_embeddings_2d):
            with patch('pygv.visualization.MDTrajectoryVisualizer', mock_viz_class):
                result = generate_interactive_report(
                    probs=sample_probs,
                    embeddings=sample_embeddings_2d,
                    edge_attentions=att,
                    edge_indices=idx,
                    topology_file="dummy.pdb",
                    save_dir=str(tmp_path),
                    protein_name="test_protein",
                    n_nodes=n_nodes,
                )

        assert result is not None
        assert result.endswith("test_protein_interactive_report.html")
        mock_viz_instance.add_timescale.assert_called_once()
        mock_viz_instance.set_protein_structure.assert_called_once()
        mock_viz_instance.generate.assert_called_once()

    def test_infers_n_nodes_from_edge_indices(self, sample_probs, sample_embeddings_2d, sample_edge_data, tmp_path):
        from pygv.utils.interactive_report import generate_interactive_report

        att, idx, _ = sample_edge_data

        mock_viz_instance = MagicMock()
        mock_viz_class = MagicMock(return_value=mock_viz_instance)

        with patch('pygv.utils.interactive_report.reduce_embeddings_to_2d', return_value=sample_embeddings_2d):
            with patch('pygv.visualization.MDTrajectoryVisualizer', mock_viz_class):
                result = generate_interactive_report(
                    probs=sample_probs,
                    embeddings=sample_embeddings_2d,
                    edge_attentions=att,
                    edge_indices=idx,
                    topology_file="dummy.pdb",
                    save_dir=str(tmp_path),
                    n_nodes=None,  # should be inferred
                )

        assert result is not None

    def test_returns_none_when_no_edge_indices_and_no_n_nodes(self, sample_probs, sample_embeddings_2d, tmp_path):
        from pygv.utils.interactive_report import generate_interactive_report

        all_none_att = [None] * 50
        all_none_idx = [None] * 50

        result = generate_interactive_report(
            probs=sample_probs,
            embeddings=sample_embeddings_2d,
            edge_attentions=all_none_att,
            edge_indices=all_none_idx,
            topology_file="dummy.pdb",
            save_dir=str(tmp_path),
            n_nodes=None,
        )
        assert result is None


# ============================================================================
# Tests for subsample_frames
# ============================================================================

class TestSubsampleFrames:

    def test_passthrough_when_below_max(self, sample_probs, sample_embeddings_2d, sample_edge_data):
        from pygv.utils.interactive_report import subsample_frames
        att, idx, _ = sample_edge_data
        # 50 frames, max_frames=100 → no subsampling
        sub_p, sub_e, sub_a, sub_i, sel_idx = subsample_frames(
            sample_probs, sample_embeddings_2d, att, idx, max_frames=100,
        )
        np.testing.assert_array_equal(sub_p, sample_probs)
        np.testing.assert_array_equal(sub_e, sample_embeddings_2d)
        assert len(sub_a) == 50
        assert len(sub_i) == 50
        np.testing.assert_array_equal(sel_idx, np.arange(50))

    def test_subsamples_to_max_frames(self, sample_edge_data):
        from pygv.utils.interactive_report import subsample_frames
        n_frames = 200
        n_states = 4
        raw = np.random.rand(n_frames, n_states).astype(np.float32)
        probs = raw / raw.sum(axis=1, keepdims=True)
        embeddings = np.random.randn(n_frames, 8).astype(np.float32)
        att = [np.random.rand(10).astype(np.float32) for _ in range(n_frames)]
        idx = [np.random.randint(0, 5, size=(2, 10)) for _ in range(n_frames)]

        max_frames = 50
        sub_p, sub_e, sub_a, sub_i, sel_idx = subsample_frames(
            probs, embeddings, att, idx, max_frames=max_frames,
        )
        assert len(sub_p) <= max_frames
        assert len(sub_e) <= max_frames
        assert len(sub_a) <= max_frames
        assert len(sub_i) <= max_frames
        assert len(sel_idx) == len(sub_p)

    def test_preserves_state_distribution(self):
        from pygv.utils.interactive_report import subsample_frames
        n_frames = 1000
        # Create 3 states with known proportions: 50%, 30%, 20%
        probs = np.zeros((n_frames, 3), dtype=np.float32)
        probs[:500, 0] = 1.0   # State 0: 50%
        probs[500:800, 1] = 1.0  # State 1: 30%
        probs[800:, 2] = 1.0   # State 2: 20%
        embeddings = np.random.randn(n_frames, 4).astype(np.float32)
        att = [None] * n_frames
        idx = [None] * n_frames

        max_frames = 100
        sub_p, sub_e, sub_a, sub_i, sel_idx = subsample_frames(
            probs, embeddings, att, idx, max_frames=max_frames,
        )
        sub_states = np.argmax(sub_p, axis=1)
        counts = np.bincount(sub_states, minlength=3)
        total = counts.sum()
        # Check proportions are approximately preserved (within 10%)
        assert abs(counts[0] / total - 0.5) < 0.1
        assert abs(counts[1] / total - 0.3) < 0.1
        assert abs(counts[2] / total - 0.2) < 0.1

    def test_output_shapes_consistent(self):
        from pygv.utils.interactive_report import subsample_frames
        n_frames = 100
        probs = np.random.rand(n_frames, 5).astype(np.float32)
        probs /= probs.sum(axis=1, keepdims=True)
        embeddings = np.random.randn(n_frames, 8).astype(np.float32)
        att = [np.random.rand(10).astype(np.float32) for _ in range(n_frames)]
        idx = [np.random.randint(0, 5, size=(2, 10)) for _ in range(n_frames)]

        sub_p, sub_e, sub_a, sub_i, sel_idx = subsample_frames(
            probs, embeddings, att, idx, max_frames=30,
        )
        assert sub_p.shape[0] == sub_e.shape[0]
        assert len(sub_a) == sub_p.shape[0]
        assert len(sub_i) == sub_p.shape[0]
        assert len(sel_idx) == sub_p.shape[0]
        assert sub_p.shape[1] == 5
        assert sub_e.shape[1] == 8


# ============================================================================
# Tests for generate_merged_interactive_report
# ============================================================================

class TestGenerateMergedInteractiveReport:

    def _create_mock_experiment(self, tmp_path, lag_times, n_states, n_frames=50,
                                 n_nodes=10, embedding_dim=8, layout='ragged',
                                 rng_seed=None):
        """Create a mock experiment directory with saved artifacts.

        ``layout='ragged'`` writes edge_attentions.npz / edge_indices.npz as
        analyze_vampnet_outputs does now; ``layout='legacy'`` writes the old
        one-.npy-per-frame directories, which the report must still read.
        """
        if rng_seed is not None:
            np.random.seed(rng_seed)
        analysis_dir = tmp_path / 'analysis'
        for lag in lag_times:
            subdir = analysis_dir / f'lag{lag}ns_{n_states}states'
            subdir.mkdir(parents=True)

            # Create probs and embeddings
            raw = np.random.rand(n_frames, n_states).astype(np.float32)
            probs = raw / raw.sum(axis=1, keepdims=True)
            embeddings = np.random.randn(n_frames, embedding_dim).astype(np.float32)
            np.savez(str(subdir / 'transformed_traj.npz'), probs)
            np.savez(str(subdir / 'embeddings.npz'), embeddings)

            # Create edge attentions and indices
            atts, idxs = [], []
            for i in range(n_frames):
                sources = np.random.randint(0, n_nodes, size=20)
                targets = np.random.randint(0, n_nodes, size=20)
                idxs.append(np.stack([sources, targets], axis=0))
                atts.append(np.random.rand(20).astype(np.float32))
            if layout == 'legacy':
                att_dir = subdir / 'edge_attentions'
                idx_dir = subdir / 'edge_indices'
                att_dir.mkdir()
                idx_dir.mkdir()
                for i in range(n_frames):
                    np.save(str(att_dir / f'attention_{i:05d}.npy'), atts[i])
                    np.save(str(idx_dir / f'edge_indices_{i:05d}.npy'), idxs[i])
            else:
                from pygv.utils.ragged_io import save_edge_artifacts
                save_edge_artifacts(str(subdir), atts, idxs)

        return str(tmp_path)

    def test_returns_none_when_pygviz_missing(self, tmp_path):
        from pygv.utils.interactive_report import generate_merged_interactive_report
        exp_dir = self._create_mock_experiment(tmp_path, [1, 5], 3)
        with patch.dict('sys.modules', {'pygv.visualization': None}):
            result = generate_merged_interactive_report(
                experiment_dir=exp_dir,
                topology_file="dummy.pdb",
            )
            assert result is None

    def test_returns_none_when_no_analysis_dir(self, tmp_path):
        from pygv.utils.interactive_report import generate_merged_interactive_report
        # Empty dir, no analysis/
        result = generate_merged_interactive_report(
            experiment_dir=str(tmp_path),
            topology_file="dummy.pdb",
        )
        # Should return None (pygviz may or may not be available, but no analysis dir)
        assert result is None

    def test_produces_single_html_with_multiple_timescales(self, tmp_path):
        from pygv.utils.interactive_report import generate_merged_interactive_report

        exp_dir = self._create_mock_experiment(tmp_path, [1, 5], 3)

        mock_viz_instance = MagicMock()
        mock_viz_class = MagicMock(return_value=mock_viz_instance)

        with patch('pygv.utils.interactive_report.reduce_embeddings_to_2d',
                    side_effect=lambda e, **kw: e[:, :2] if e.shape[1] >= 2 else e):
            with patch('pygv.visualization.MDTrajectoryVisualizer', mock_viz_class):
                result = generate_merged_interactive_report(
                    experiment_dir=exp_dir,
                    topology_file="dummy.pdb",
                    protein_name="test_protein",
                    max_frames=5000,
                )

        assert result is not None
        assert result.endswith("test_protein_interactive_report.html")
        # Should have add_timescale called once per lag time
        assert mock_viz_instance.add_timescale.call_count == 2
        mock_viz_instance.set_protein_structure.assert_called_once()
        mock_viz_instance.generate.assert_called_once()

    def _render_attention(self, exp_dir):
        """Run the merged report with a mocked visualizer; return the
        residue attention passed for each timescale."""
        from pygv.utils.interactive_report import generate_merged_interactive_report

        mock_viz_instance = MagicMock()
        mock_viz_class = MagicMock(return_value=mock_viz_instance)
        with patch('pygv.utils.interactive_report.reduce_embeddings_to_2d',
                   side_effect=lambda e, **kw: e[:, :2] if e.shape[1] >= 2 else e):
            with patch('pygv.visualization.MDTrajectoryVisualizer', mock_viz_class):
                result = generate_merged_interactive_report(
                    experiment_dir=exp_dir,
                    topology_file="dummy.pdb",
                    protein_name="test_protein",
                    max_frames=5000,
                )
        assert result is not None
        mock_viz_instance.generate.assert_called_once()
        return [np.asarray(c.kwargs['attention_values'])
                for c in mock_viz_instance.add_timescale.call_args_list]

    def test_renders_identically_from_ragged_and_legacy_layouts(self, tmp_path):
        """W5: the report reads the new ragged containers and, unchanged,
        runs analysed with the old one-file-per-frame layout."""
        new_dir = self._create_mock_experiment(tmp_path / 'new', [1, 5], 3,
                                               layout='ragged', rng_seed=7)
        old_dir = self._create_mock_experiment(tmp_path / 'old', [1, 5], 3,
                                               layout='legacy', rng_seed=7)
        sub = os.path.join(new_dir, 'analysis', 'lag1ns_3states')
        assert os.path.isfile(os.path.join(sub, 'edge_attentions.npz'))
        assert not os.path.isdir(os.path.join(sub, 'edge_attentions'))

        att_new = self._render_attention(new_dir)
        att_old = self._render_attention(old_dir)
        assert len(att_new) == len(att_old) == 2
        for a, b in zip(att_new, att_old):
            assert a.shape == b.shape
            # Attention actually reached the report (all-zero would mean the
            # edge artifacts were not found).
            assert np.abs(a).sum() > 0
            np.testing.assert_allclose(a, b)

    def test_subsamples_when_frames_exceed_max(self, tmp_path):
        from pygv.utils.interactive_report import generate_merged_interactive_report

        # 200 frames, max_frames=50
        exp_dir = self._create_mock_experiment(tmp_path, [1], 3, n_frames=200)

        mock_viz_instance = MagicMock()
        mock_viz_class = MagicMock(return_value=mock_viz_instance)

        with patch('pygv.utils.interactive_report.reduce_embeddings_to_2d',
                    side_effect=lambda e, **kw: e[:, :2] if e.shape[1] >= 2 else e):
            with patch('pygv.visualization.MDTrajectoryVisualizer', mock_viz_class):
                result = generate_merged_interactive_report(
                    experiment_dir=exp_dir,
                    topology_file="dummy.pdb",
                    max_frames=50,
                )

        assert result is not None
        # Check that add_timescale was called with subsampled data (<=50 frames)
        call_args = mock_viz_instance.add_timescale.call_args
        embeddings_arg = call_args[1]['embeddings'] if 'embeddings' in call_args[1] else call_args[0][1]
        assert len(embeddings_arg) <= 50


# ============================================================================
# Tests for set_prep_data and state_attention_avg
# ============================================================================

class TestSetPrepData:

    def test_valid_prep_data(self):
        from pygv.visualization import MDTrajectoryVisualizer
        viz = MDTrajectoryVisualizer()
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        labels = np.array([0, 1, 0], dtype=np.int32)
        viz.set_prep_data(embeddings, labels)
        assert viz.prep_data is not None
        assert viz.prep_data['n_frames'] == 3
        assert viz.prep_data['n_states'] == 2

    def test_invalid_prep_embeddings_shape(self):
        from pygv.visualization import MDTrajectoryVisualizer
        viz = MDTrajectoryVisualizer()
        embeddings_3d = np.random.randn(10, 3).astype(np.float32)
        labels = np.zeros(10, dtype=np.int32)
        with pytest.raises(ValueError, match="shape"):
            viz.set_prep_data(embeddings_3d, labels)

    def test_invalid_prep_embeddings_nan(self):
        from pygv.visualization import MDTrajectoryVisualizer
        viz = MDTrajectoryVisualizer()
        embeddings = np.array([[1.0, np.nan], [3.0, 4.0]])
        labels = np.array([0, 1])
        with pytest.raises(ValueError, match="NaN"):
            viz.set_prep_data(embeddings, labels)

    def test_invalid_cluster_labels_length(self):
        from pygv.visualization import MDTrajectoryVisualizer
        viz = MDTrajectoryVisualizer()
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]])
        labels = np.array([0, 1, 2])  # wrong length
        with pytest.raises(ValueError, match="length"):
            viz.set_prep_data(embeddings, labels)

    def test_negative_cluster_labels(self):
        from pygv.visualization import MDTrajectoryVisualizer
        viz = MDTrajectoryVisualizer()
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]])
        labels = np.array([0, -1])
        with pytest.raises(ValueError, match="negative"):
            viz.set_prep_data(embeddings, labels)

    def test_prep_data_in_json(self):
        from pygv.visualization import MDTrajectoryVisualizer
        import json
        viz = MDTrajectoryVisualizer()
        # Set prep data
        prep_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        prep_labels = np.array([0, 1], dtype=np.int32)
        viz.set_prep_data(prep_emb, prep_labels, {'chosen_source': 'tsne_2'})
        # Add a minimal timescale so to_json() works
        viz.add_timescale(
            lagtime=1,
            embeddings=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
            frame_indices=np.array([0, 1]),
            state_assignments=np.array([0, 1]),
            transition_matrix=np.array([[0.8, 0.2], [0.3, 0.7]]),
            attention_values=np.random.rand(2, 5).astype(np.float32),
        )
        data = json.loads(viz.to_json())
        assert 'prep' in data
        assert data['prep']['n_frames'] == 2
        assert data['prep']['source'] == 'tsne_2'
        assert 'prep_bounds' in data
        assert data['prep_bounds']['min_x'] == 1.0
        assert data['prep_bounds']['max_x'] == 3.0

    def test_state_attention_avg_computed(self):
        from pygv.visualization import MDTrajectoryVisualizer
        import json
        viz = MDTrajectoryVisualizer()
        viz.add_timescale(
            lagtime=1,
            embeddings=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
            frame_indices=np.array([0, 1]),
            state_assignments=np.array([0, 1]),
            transition_matrix=np.array([[0.8, 0.2], [0.3, 0.7]]),
            attention_values=np.array([[0.2, 0.8], [0.6, 0.4]], dtype=np.float32),
        )
        data = json.loads(viz.to_json())
        assert 'state_attention_avg' in data['timescales'][0]
        avg = data['timescales'][0]['state_attention_avg']
        assert len(avg) == 2  # 2 states
        assert len(avg[0]) == 2  # 2 residues
