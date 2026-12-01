"""
Full-frame kinetics and the Koopman eigenvalue guard.

Analysis caps its attention/embedding pass at ``analysis_max_frames`` (50k
contiguous blocks). Kinetics from those blocks were correctly calibrated but
noisy for rare states: on Trp-cage seed 0 a state with 1.2% population that
appeared in one of 32 blocks gave Koopman eigenvalues of 1.002-1.048, and the
slowest ITS jumped between ~1.5 us and 1e7-1e9 ns from one lag to the next.

Two fixes are pinned here:
1. the stationary eigenvalue is the one closest to 1, and non-physical
   eigenvalues >= 1 are dropped (``implied_timescales_from_koopman``);
2. kinetics run on a separate probabilities-only pass over every frame
   (``create_kinetics_loader`` / ``infer_state_probs``), saved as
   ``kinetics_probs.npz`` and preferred by every reader.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pygv.utils.its import implied_timescales_from_koopman, get_its
from pygv.utils.segments import (save_kinetics_probs, load_kinetics_probs,
                                 load_probs_for_kinetics, save_segment_lengths)
from tests.test_fail_loudly import stubbed_analysis  # noqa: F401  (fixture)


# --------------------------------------------------------------------------
# Eigenvalue guard
# --------------------------------------------------------------------------

def test_spurious_eigenvalue_above_one_is_dropped():
    """Old code took the largest |lambda| (1.04) as stationary, so the true
    stationary eigenvalue 1.0 became process 2 with ITS = -lag/ln(1) = inf."""
    lag = 10.0
    K = np.diag([1.04, 1.0, 0.9])
    its, n_dropped = implied_timescales_from_koopman(K, lag)
    assert n_dropped == 1
    assert its.shape == (2,)
    assert its[0] == pytest.approx(-lag / np.log(0.9))
    assert np.isnan(its[1])


def test_healthy_spectrum_is_unchanged():
    lag = 5.0
    K = np.diag([1.0, 0.95, 0.5])
    its, n_dropped = implied_timescales_from_koopman(K, lag)
    assert n_dropped == 0
    np.testing.assert_allclose(its, [-lag / np.log(0.95), -lag / np.log(0.5)])


def test_get_its_applies_the_guard(monkeypatch):
    """The spectrum Trp-cage seed 0 produced at bad lags (a spurious 1.04):
    old get_its reported the stationary process as process 2 (ITS = inf)."""
    import pygv.utils.its as its_mod
    monkeypatch.setattr(its_mod, "estimate_koopman_op",
                        lambda segments, lag: np.diag([1.04, 1.0, 0.9]))
    probs = np.full((100, 3), 1 / 3)
    its, _ = get_its(probs, [10.0], timestep=1.0)
    assert its[0, 0] == pytest.approx(-10.0 / np.log(0.9))
    assert np.isnan(its[1, 0])


# --------------------------------------------------------------------------
# Probabilities-only inference
# --------------------------------------------------------------------------

class _ToyBatch:
    def __init__(self, x):
        self.x = x

    def to(self, device):
        return self


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 3)

    def forward(self, batch, return_features=False, apply_classifier=True):
        emb = self.lin(batch.x)
        return torch.softmax(emb, dim=1), emb


def test_infer_state_probs_covers_every_frame_in_order():
    from pygv.utils.analysis import infer_state_probs
    torch.manual_seed(0)
    model = _ToyModel()
    x = torch.randn(103, 2)
    loader = [_ToyBatch(x[i:i + 10]) for i in range(0, 103, 10)]
    probs = infer_state_probs(model, loader, torch.device("cpu"))
    expected = torch.softmax(model.lin(x), 1).detach().numpy()
    assert probs.shape == (103, 3)
    np.testing.assert_allclose(probs, expected, rtol=1e-6, atol=1e-7)


# --------------------------------------------------------------------------
# Kinetics loader: all frames by default, contiguous blocks when capped
# --------------------------------------------------------------------------

class _Frames(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor([float(i)])


def _dataset(n, boundaries=None, continuous=True):
    return SimpleNamespace(
        get_frames_dataset=lambda return_pairs=False: _Frames(n),
        trajectory_boundaries=boundaries, continuous=continuous,
        _infer_timestep=lambda timestep_override_ns=None: 1000.0)   # 1 ns


def _args(**kw):
    base = dict(lag_time=2.0, stride=1, timestep=None, batch_size=50, cpu=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_kinetics_loader_uses_all_frames_by_default(monkeypatch):
    from pygv.pipe import analysis as an
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    loader, lengths = an.create_kinetics_loader(_dataset(1234), _args())
    assert lengths == [1234]
    got = torch.cat([b for b in loader]).squeeze(1).numpy()
    np.testing.assert_array_equal(got, np.arange(1234))


def test_kinetics_loader_respects_trajectory_boundaries(monkeypatch):
    from pygv.pipe import analysis as an
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    _, lengths = an.create_kinetics_loader(
        _dataset(1000, boundaries=[0, 400, 1000], continuous=False), _args())
    assert lengths == [400, 600]


def test_kinetics_loader_cap_takes_contiguous_blocks(monkeypatch):
    from pygv.pipe import analysis as an
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    loader, lengths = an.create_kinetics_loader(
        _dataset(10_000), _args(kinetics_max_frames=3000))
    got = torch.cat([b for b in loader]).squeeze(1).numpy().astype(int)
    assert len(got) == 3000 == sum(lengths)
    for run in np.split(got, np.cumsum(lengths)[:-1]):
        assert np.all(np.diff(run) == 1)


# --------------------------------------------------------------------------
# Wiring: run_analysis computes kinetics from the full-frame pass
# --------------------------------------------------------------------------

def test_run_analysis_feeds_kinetics_from_full_frame_pass(stubbed_analysis, tmp_path):
    import pygv.pipe.analysis as an
    import pygv.utils.analysis as ua
    run, patch = stubbed_analysis
    capped = run.state["probs"]                       # 200 frames (attention pass)
    full = np.random.default_rng(5).dirichlet(np.ones(3), size=900).astype(np.float32)
    seen = {}

    patch("analysis", "create_kinetics_loader", lambda dataset, args: ("LOADER", [500, 400]))
    patch("utils.analysis", "infer_state_probs",
          lambda model, loader, device, desc=None: full if loader == "LOADER" else None)

    def tm(**k):
        seen["probs"], seen["segments"] = k["probs"], k["segment_lengths"]
        return np.full((3, 3), 1 / 3), None
    patch("utils.analysis", "calculate_transition_matrices", tm)

    results = run()
    assert seen["probs"] is full and seen["segments"] == [500, 400]
    assert results["probs"] is capped                 # attention/structures unchanged
    probs, lengths = load_kinetics_probs(results["paths"]["analysis_dir"])
    np.testing.assert_allclose(probs, full)
    assert lengths == [500, 400]


# --------------------------------------------------------------------------
# Persistence and reader preference
# --------------------------------------------------------------------------

def test_kinetics_probs_roundtrip_and_preference(tmp_path):
    capped = np.full((10, 2), 0.5, dtype=np.float32)
    np.savez(tmp_path / "transformed_traj.npz", capped)
    save_segment_lengths(str(tmp_path), [6, 4])
    probs, lengths = load_probs_for_kinetics(tmp_path)           # old run: fallback
    assert len(probs) == 10 and lengths == [6, 4]

    full = np.random.default_rng(0).dirichlet(np.ones(2), size=50).astype(np.float32)
    save_kinetics_probs(str(tmp_path), full, [50])
    probs, lengths = load_probs_for_kinetics(tmp_path)           # new run: full frames
    np.testing.assert_allclose(probs, full)
    assert lengths == [50]


def test_load_probs_for_kinetics_missing(tmp_path):
    assert load_probs_for_kinetics(tmp_path) is None
    assert load_kinetics_probs(tmp_path) is None
