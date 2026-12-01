"""The data-bound integration tests read $PYGV_TEST_DATA and skip with a reason.

They used to hardcode /mnt/hdd and /home/<user> paths. These checks pin the new
contract: no machine default, a reason that says what to set, and a resolved
path once the variable points at the expected layout.
"""

import importlib
import os

import pytest

from tests import data_paths
from tests.data_paths import AB42_TOP_REL, AB42_TRAJ_REL, ENV_VAR


def _reload(module_name):
    return importlib.reload(importlib.import_module(module_name))


@pytest.mark.parametrize("module_name", [
    "tests.test_pipeline_integration",
    "tests.test_phase5_integration",
])
def test_unset_env_var_skips_with_reason_and_no_hardcoded_path(monkeypatch, module_name):
    monkeypatch.delenv(ENV_VAR, raising=False)
    mod = _reload(module_name)
    assert mod.DATA_AVAILABLE is False
    assert ENV_VAR in mod.AB42_SKIP_REASON
    # Nothing points at a guessed machine-specific location.
    assert mod.AB42_TRAJ_DIR == "" and mod.AB42_TOPOLOGY == ""


def test_env_var_without_dataset_names_the_missing_paths(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    traj, top, ok, reason = data_paths.dataset(AB42_TRAJ_REL, AB42_TOP_REL, "AB42")
    assert not ok
    assert str(tmp_path) in reason and "topol.pdb" in reason


@pytest.mark.parametrize("module_name", [
    "tests.test_pipeline_integration",
    "tests.test_phase5_integration",
])
def test_env_var_with_expected_layout_resolves(monkeypatch, tmp_path, module_name):
    (tmp_path / AB42_TRAJ_REL).mkdir(parents=True)
    (tmp_path / AB42_TOP_REL).write_text("END\n")
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    try:
        mod = _reload(module_name)
        assert mod.DATA_AVAILABLE is True
        assert mod.AB42_TRAJ_DIR == os.path.join(str(tmp_path), AB42_TRAJ_REL)
        assert mod.AB42_TOPOLOGY == os.path.join(str(tmp_path), AB42_TOP_REL)
    finally:
        monkeypatch.undo()
        _reload(module_name)  # leave the module as the real environment sees it
