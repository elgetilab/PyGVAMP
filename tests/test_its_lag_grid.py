"""The post-training ITS lag grid is built in frames (W6).

It used to be integer ns from 1 regardless of the frame spacing, so with
2.5 ns analysed frames (ab42, stride 10) lags 1 ns and 2 ns... rounded to
round(1/2.5) = 0 frames: an identity Koopman matrix and an infinite ITS, and
neighbouring ns lags collapsed onto the same frame count.
"""

import numpy as np
import pytest

from pygv.pipe.training import build_its_lag_grid
from pygv.utils.its import get_its


@pytest.mark.parametrize("frame_ns", [0.001, 0.2, 0.25, 2.5, 5.0, 7.3])
@pytest.mark.parametrize("max_tau", [10, 50, 250, 1000])
def test_every_lag_is_a_distinct_whole_number_of_frames(frame_ns, max_tau):
    grid = build_its_lag_grid(max_tau, frame_ns)
    frames = [int(round(lag / frame_ns)) for lag in grid]
    assert min(frames) >= 1, f"a lag rounds to 0 frames: {grid[:5]}"
    assert len(set(frames)) == len(frames), "two lags map to the same frame count"
    for lag, k in zip(grid, frames):
        assert lag == pytest.approx(k * frame_ns, rel=1e-9)
    assert 1 <= len(grid) <= 200
    if frame_ns <= max_tau:
        assert max(grid) <= max_tau + 1e-9
        assert grid[0] == pytest.approx(frame_ns)


def test_coarse_frames_reach_max_tau_exactly():
    grid = build_its_lag_grid(250, 2.5)
    assert grid[0] == 2.5 and grid[-1] == 250.0 and len(grid) == 100


def test_fine_frames_are_thinned_to_max_points():
    grid = build_its_lag_grid(250, 0.001)
    assert len(grid) <= 200
    assert grid[-1] <= 250


def test_frame_longer_than_max_tau_gives_one_frame():
    assert build_its_lag_grid(10, 50.0) == [50.0]


def test_nonpositive_frame_rejected():
    with pytest.raises(ValueError):
        build_its_lag_grid(250, 0.0)


def test_its_is_finite_on_a_coarse_grid():
    """End to end through get_its: a two-state chain at 2.5 ns per frame.

    With the old integer-ns grid the first lag (1 ns) was 0 frames and its ITS
    came out infinite/undefined; on the frame grid every value is finite.
    """
    rng = np.random.default_rng(0)
    p_stay = 0.95
    states = [0]
    for _ in range(20_000):
        states.append(states[-1] if rng.random() < p_stay else 1 - states[-1])
    probs = np.eye(2)[np.array(states)]
    frame_ns = 2.5
    grid = build_its_lag_grid(50, frame_ns)
    its, lags = get_its(probs, grid, stride=1, timestep=frame_ns)
    assert np.all(np.isfinite(its)), its
    # Exact answer for this chain: t = -tau / ln(2 p_stay - 1); at one frame:
    expected = -frame_ns / np.log(2 * p_stay - 1)
    assert its[0, 0] == pytest.approx(expected, rel=0.1)
