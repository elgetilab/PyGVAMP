"""continuous=True over many trajectory files warns (W6).

The default (continuous=True) joins every file into one trajectory, so
time-lagged training pairs cross every file seam. For a dataset of independent
runs (Abeta42: 5119 files) that silently mixes unrelated frames into training.
The default is deliberately NOT changed (it would change the training data of
every existing campaign); loading many files that way now warns instead.
"""

import warnings

import pytest

from pygv.dataset.vampnet_dataset import (
    CONTINUOUS_MANY_FILES, VAMPNetDataset, continuous_seam_warning,
)
from tests.synthetic_md import write_two_state_system


def _dataset(tmp_path, n_files, continuous):
    top, trajs, _ = write_two_state_system(tmp_path / "md", n_files=n_files, n_frames=12)
    return VAMPNetDataset(
        trajectory_files=trajs, topology_file=top, lag_time=1.0, timestep=1.0,
        n_neighbors=3, selection="all", continuous=continuous, use_cache=False,
    )


def _seam_warnings(caught):
    return [w for w in caught if "--no_continuous" in str(w.message)]


def test_many_files_continuous_warns(tmp_path, capsys):
    n = CONTINUOUS_MANY_FILES + 2
    with pytest.warns(UserWarning, match="--no_continuous"):
        _dataset(tmp_path, n, continuous=True)
    assert f"WARNING: {n} trajectory files are concatenated" in capsys.readouterr().out


def test_many_files_non_continuous_is_silent(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _dataset(tmp_path, CONTINUOUS_MANY_FILES + 2, continuous=False)
    assert not _seam_warnings(caught)


def test_few_files_continuous_is_silent(tmp_path):
    """A run split into a few segments is the legitimate continuous case."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _dataset(tmp_path, 3, continuous=True)
    assert not _seam_warnings(caught)


def test_default_is_unchanged():
    import inspect
    from pygv.config import BaseConfig
    assert BaseConfig().continuous is True
    assert inspect.signature(VAMPNetDataset).parameters["continuous"].default is True


@pytest.mark.parametrize("n,continuous,warns", [
    (1, True, False), (CONTINUOUS_MANY_FILES - 1, True, False),
    (CONTINUOUS_MANY_FILES, True, True), (5119, True, True), (5119, False, False),
])
def test_threshold(n, continuous, warns):
    msg = continuous_seam_warning(n, continuous)
    assert (msg is not None) == warns
    if warns:
        assert f"{n - 1} file seams" in msg
