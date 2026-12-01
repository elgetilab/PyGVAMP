"""
Matplotlib version compatibility.

pygv is meant to install as a module on machines with whatever matplotlib the
environment resolves to (hugin's module env, a CentOS-7 venv on the
university cluster, a user's laptop). On the cluster, matplotlib 3.11 has no
``matplotlib.cm.get_cmap`` (removed in 3.9); the analysis phase called it,
raised, and the pipeline caught the exception and exited 0 with
``analysis_completed == []`` (Trp-cage baseline seed 0, job 2181507).

The existing analysis tests never reached those plotting functions, so the
suite was green on both machines. Two layers here so that cannot recur:

1. A source scan for matplotlib APIs that have been REMOVED in a release we
   could plausibly install. It covers every call site, including code no
   test executes (dead/legacy plotting paths included).
2. Smoke tests that actually render the plotting functions which use
   colormaps, under the headless Agg backend, against the installed
   matplotlib.
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: compute nodes have no display

import numpy as np
import pytest

PYGV_ROOT = Path(__file__).resolve().parent.parent / "pygv"

# pattern -> (removed in, replacement). Patterns match source text.
REMOVED_MPL_APIS = {
    r"\bcm\.get_cmap\(": (
        "3.9", "matplotlib.pyplot.get_cmap(name) or matplotlib.colormaps[name]"),
    r"\bcm\.register_cmap\(": (
        "3.9", "matplotlib.colormaps.register(cmap)"),
    r"\bcm\.unregister_cmap\(": (
        "3.9", "matplotlib.colormaps.unregister(name)"),
    r"\bcm\.cmap_d\b": (
        "3.6", "matplotlib.colormaps"),
    r"""style\.use\(\s*['"]seaborn(?!-v0_8)""": (
        "3.8", "'seaborn-v0_8-<name>' or plain seaborn.set_theme()"),
}


def _pygv_sources():
    files = sorted(PYGV_ROOT.rglob("*.py"))
    assert files, f"no sources found under {PYGV_ROOT}"
    return files


@pytest.mark.parametrize("pattern", sorted(REMOVED_MPL_APIS))
def test_no_removed_matplotlib_api_in_source(pattern):
    removed_in, replacement = REMOVED_MPL_APIS[pattern]
    regex = re.compile(pattern)
    hits = []
    for path in _pygv_sources():
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if regex.search(line):
                hits.append(f"{path.relative_to(PYGV_ROOT.parent)}:{lineno}: {line.strip()}")
    assert not hits, (
        f"matplotlib API removed in {removed_in}; use {replacement} instead:\n"
        + "\n".join(hits)
    )


# --------------------------------------------------------------------------
# Smoke tests: render the colormap-using plots with the installed matplotlib
# --------------------------------------------------------------------------

N_STATES = 3
N_ATOMS = 6


@pytest.fixture
def attention_maps():
    rng = np.random.default_rng(0)
    return rng.random((N_STATES, N_ATOMS, N_ATOMS))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt
    plt.close("all")


def _pngs(directory):
    return sorted(Path(directory).rglob("*.png"))


def test_plot_transition_probabilities_renders(tmp_path):
    from pygv.utils.plotting import plot_transition_probabilities

    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(N_STATES), size=500)
    plot_transition_probabilities(
        probs, save_dir=str(tmp_path), protein_name="toy",
        lag_time=1.0, stride=1, timestep=0.1,
    )
    assert _pngs(tmp_path), "no figure written"


def test_plot_state_edge_attention_maps_renders(tmp_path, attention_maps):
    from pygv.utils.plotting import plot_state_edge_attention_maps

    plot_state_edge_attention_maps(
        attention_maps,
        state_populations=np.array([0.5, 0.3, 0.2]),
        save_dir=str(tmp_path), protein_name="toy",
    )
    assert _pngs(tmp_path), "no figure written"


def test_plot_state_attention_weights_renders(tmp_path, attention_maps):
    from pygv.utils.plotting import plot_state_attention_weights

    plot_state_attention_weights(
        attention_maps, save_dir=str(tmp_path), protein_name="toy",
    )
    assert _pngs(tmp_path), "no figure written"
