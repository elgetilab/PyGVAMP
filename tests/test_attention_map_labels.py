"""
Edge-attention heatmaps for graphs with several nodes per residue.

``run_analysis`` passes the residue numbers of the selection to
``plot_state_edge_attention_maps`` as tick labels. That assumed one graph node
per residue (a Cα selection). Alanine dipeptide with the heavy-atom selection
``'not element H'`` has 10 nodes in 3 residues; matplotlib raised "The number
of FixedLocator locations (10) ... does not match the number of labels (3)",
the exception aborted the analysis phase, and the pipeline exited 0 with
``analysis_completed == []`` (found while writing docs/tutorial_alanine.md).
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from pygv.utils.plotting import plot_state_edge_attention_maps


def _maps(n_states, n_nodes, seed=0):
    rng = np.random.default_rng(seed)
    maps = rng.random((n_states, n_nodes, n_nodes))
    pops = np.full(n_states, 1.0 / n_states)
    return maps, pops


@pytest.mark.parametrize("n_nodes", [10, 40])  # both tick branches (<=30, >30)
def test_more_nodes_than_residues_renders(tmp_path, n_nodes):
    maps, pops = _maps(3, n_nodes)
    plot_state_edge_attention_maps(
        state_attention_maps=maps, state_populations=pops,
        save_dir=str(tmp_path), protein_name="ala", threshold=0.001,
        residue_indices=[1, 2, 3],  # 3 residues for n_nodes atoms
    )
    for s in range(1, 4):
        assert (tmp_path / f"ala_state_{s}_attention.png").is_file()


def test_one_node_per_residue_still_uses_residue_numbers(tmp_path, monkeypatch):
    import matplotlib.axes

    seen = []
    orig = matplotlib.axes.Axes.set_xticklabels

    def spy(self, labels, *a, **k):
        seen.append([str(x) for x in labels])
        return orig(self, labels, *a, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "set_xticklabels", spy)
    maps, pops = _maps(2, 4)
    plot_state_edge_attention_maps(
        state_attention_maps=maps, state_populations=pops,
        save_dir=str(tmp_path), protein_name="p",
        residue_indices=[101, 102, 103, 104],
    )
    assert ["101", "102", "103", "104"] in seen
