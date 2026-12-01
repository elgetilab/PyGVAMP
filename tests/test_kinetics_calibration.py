"""
Time calibration of the kinetic estimators (transition matrix, ITS, CK).

Analysis caps inference at ``analysis_max_frames``. It used to pick those
frames uniformly at random, so neighbouring rows were ``n_frames / cap``
frames apart while ITS/CK treated them as one frame apart: every timescale
from a system larger than the cap was too short by roughly that factor
(~21x on Trp-cage, ~295x on NTL9). Separately, with ``continuous=False``,
transitions were counted across the seam between independent trajectories.

These tests pin the fix (``pygv.utils.segments``): contiguous-block
subsampling plus segment-aware estimators. The ground truth is a two-state
Markov chain with switching probability p per frame, whose slow implied
timescale is exactly ``-1 / ln(1 - 2p)`` frames.
"""

import numpy as np
import pytest

from pygv.utils.segments import (
    contiguous_block_subsample, split_segments, trajectory_segments,
    block_frames_for_lag, save_segment_lengths, load_segment_lengths,
)
from pygv.utils.ck import estimate_koopman_op
from pygv.utils.its import get_its

P_SWITCH = 0.02
TRUE_ITS_FRAMES = -1.0 / np.log(1.0 - 2.0 * P_SWITCH)   # ~24.5 frames
TIMESTEP_NS = 1.0                                       # 1 frame = 1 ns


def two_state_chain(n_frames, p=P_SWITCH, seed=0):
    """One-hot state probabilities of a symmetric two-state Markov chain."""
    rng = np.random.default_rng(seed)
    flips = rng.random(n_frames) < p
    states = np.cumsum(flips) % 2
    return np.eye(2)[states]


def slow_its(probs, lag_frames, segment_lengths=None):
    its, _ = get_its(probs, [lag_frames * TIMESTEP_NS], stride=1,
                     timestep=TIMESTEP_NS, segment_lengths=segment_lengths)
    return float(its[0, 0])


# --------------------------------------------------------------------------
# The bug and the fix, end to end
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def long_chain():
    return two_state_chain(200_000)


def test_full_trajectory_recovers_true_timescale(long_chain):
    its = slow_its(long_chain, lag_frames=10)
    assert its == pytest.approx(TRUE_ITS_FRAMES, rel=0.05)


def test_random_frame_subsample_is_miscalibrated(long_chain):
    """Documents the old behaviour: scattered frames shrink timescales ~10x here."""
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(long_chain), 20_000, replace=False))
    its = slow_its(long_chain[idx], lag_frames=10)
    assert its < 0.3 * TRUE_ITS_FRAMES, (
        "random subsampling should visibly break calibration; if this fails "
        "the test no longer demonstrates the bug it guards against")


def test_block_subsample_preserves_timescale(long_chain):
    lag = 10
    indices, lengths = contiguous_block_subsample(
        [(0, len(long_chain))], max_frames=20_000,
        block_frames=block_frames_for_lag(8 * lag))
    assert len(indices) == 20_000
    its = slow_its(long_chain[indices], lag_frames=lag, segment_lengths=lengths)
    assert its == pytest.approx(TRUE_ITS_FRAMES, rel=0.15)


def test_block_subsample_without_segments_is_still_wrong(long_chain):
    """The segment lengths are part of the fix: pairs across block seams join
    frames that are far apart in time and bias timescales short. Short blocks
    (20 frames at lag 10) make half of all naive pairs cross a seam."""
    lag = 10
    indices, lengths = contiguous_block_subsample(
        [(0, len(long_chain))], max_frames=20_000, block_frames=20)
    with_seg = slow_its(long_chain[indices], lag, segment_lengths=lengths)
    no_seg = slow_its(long_chain[indices], lag)
    assert with_seg == pytest.approx(TRUE_ITS_FRAMES, rel=0.2)
    assert no_seg < 0.8 * with_seg


# --------------------------------------------------------------------------
# Trajectory seams (continuous=False)
# --------------------------------------------------------------------------

def test_transition_matrix_ignores_trajectory_seams():
    from pygv.utils.analysis import calculate_transition_matrices

    # Two independent trajectories, each stuck in one state.
    probs = np.vstack([np.tile([1.0, 0.0], (50, 1)), np.tile([0.0, 1.0], (50, 1))])
    K_seam, _ = calculate_transition_matrices(probs, lag_time=5, stride=1, timestep=1.0)
    K_seg, _ = calculate_transition_matrices(probs, lag_time=5, stride=1, timestep=1.0,
                                             segment_lengths=[50, 50])
    assert K_seam[0, 1] > 0, "without segments the seam produces spurious 0->1 transitions"
    np.testing.assert_allclose(K_seg, np.eye(2))


def test_transition_matrix_default_matches_naive_count():
    """segment_lengths=None keeps the historical single-trajectory result."""
    from pygv.utils.analysis import calculate_transition_matrices

    probs = two_state_chain(5_000, p=0.1, seed=3)
    lag = 3
    s = probs.argmax(1)
    counts = np.zeros((2, 2))
    for t in range(len(s) - lag):
        counts[s[t], s[t + lag]] += 1
    expected = counts / counts.sum(1, keepdims=True)
    K, _ = calculate_transition_matrices(probs, lag_time=lag, stride=1, timestep=1.0)
    np.testing.assert_allclose(K, expected)


def test_trajectory_segments():
    assert trajectory_segments(100, [0, 40, 100], continuous=True) == [(0, 100)]
    assert trajectory_segments(100, [0, 40, 100], continuous=False) == [(0, 40), (40, 100)]
    assert trajectory_segments(100, [0, 40], continuous=False) == [(0, 40), (40, 100)]
    assert trajectory_segments(100, None, continuous=False) == [(0, 100)]


# --------------------------------------------------------------------------
# contiguous_block_subsample contract
# --------------------------------------------------------------------------

SEGMENTS = [(0, 3000), (3000, 3500), (3500, 10_000)]


def _runs(indices, lengths):
    return np.split(indices, np.cumsum(lengths)[:-1])


def test_subsample_returns_exact_budget_sorted_unique():
    idx, lengths = contiguous_block_subsample(SEGMENTS, max_frames=4321, block_frames=700)
    assert len(idx) == 4321 == sum(lengths)
    assert np.all(np.diff(idx) > 0)


def test_subsample_runs_are_contiguous_and_inside_one_segment():
    idx, lengths = contiguous_block_subsample(SEGMENTS, max_frames=4321, block_frames=700)
    for run in _runs(idx, lengths):
        assert np.all(np.diff(run) == 1), "a run must be consecutive frames"
        assert any(s <= run[0] and run[-1] < e for s, e in SEGMENTS), \
            "a run must not cross a trajectory boundary"


def test_subsample_is_deterministic():
    a = contiguous_block_subsample(SEGMENTS, 4000, 700, seed=42)
    b = contiguous_block_subsample(SEGMENTS, 4000, 700, seed=42)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_subsample_keeps_everything_when_under_budget():
    idx, lengths = contiguous_block_subsample(SEGMENTS, max_frames=50_000, block_frames=700)
    np.testing.assert_array_equal(idx, np.arange(10_000))
    assert lengths == [3000, 500, 6500]


def test_block_frames_for_lag():
    assert block_frames_for_lag(10) == 1000          # floor
    assert block_frames_for_lag(800) == 1600         # 2x the longest lag


# --------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------

def test_koopman_is_nan_when_no_segment_exceeds_lag():
    probs = two_state_chain(100)
    K = estimate_koopman_op(split_segments(probs, [50, 50]), lag=60)
    assert np.isnan(K).all()


def test_its_is_nan_when_no_segment_exceeds_lag():
    probs = two_state_chain(100)
    its = slow_its(probs, lag_frames=60, segment_lengths=[50, 50])
    assert np.isnan(its)


def test_split_segments_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        split_segments(np.zeros((10, 2)), [4, 4])


def test_segment_lengths_roundtrip(tmp_path):
    save_segment_lengths(str(tmp_path), [3, 4, 5])
    assert load_segment_lengths(tmp_path, 12) == [3, 4, 5]
    assert load_segment_lengths(tmp_path, 13) is None      # inconsistent -> ignored
    assert load_segment_lengths(tmp_path / "missing", 12) is None


# --------------------------------------------------------------------------
# Wiring: the analysis-phase frame selection
# --------------------------------------------------------------------------

class _FakeDataset:
    def __init__(self, boundaries, continuous):
        self.trajectory_boundaries = boundaries
        self.continuous = continuous


class _Frames:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def test_select_analysis_frames_respects_boundaries_and_budget():
    from pygv.pipe.analysis import select_analysis_frames

    ds = _FakeDataset([0, 4000, 10_000], continuous=False)
    frames, lengths = select_analysis_frames(ds, _Frames(10_000), max_frames=3000,
                                             max_lag_frames=200)
    assert len(frames) == 3000 == sum(lengths)
    got = np.array([frames[i] for i in range(len(frames))])
    for run in _runs(got, lengths):
        assert np.all(np.diff(run) == 1)
        assert run[-1] < 4000 or run[0] >= 4000, "run crosses the trajectory seam"
