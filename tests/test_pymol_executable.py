"""PyMOL ensemble images: executable resolution and clean skip (W6).

``visualize_state_ensemble`` referenced ``pymol_executable`` without ever
defining it, so whenever the ``pymol`` Python module was missing it raised
NameError, which the analysis caught and printed as "PyMOL visualization
skipped". The command-line path had never produced an image. These tests run
with the ``pymol`` module made unimportable, so they exercise exactly that path,
with a fake ``pymol`` executable standing in for the real one.
"""

import stat
import sys

import pytest

from pygv.utils.plotting import resolve_pymol_executable, visualize_state_ensemble

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"),
                                reason="fake executable is a POSIX shell script")


@pytest.fixture
def no_pymol_module(monkeypatch):
    """Make ``import pymol`` raise ImportError, as on a machine without PyMOL."""
    monkeypatch.setitem(sys.modules, "pymol", None)
    monkeypatch.setitem(sys.modules, "pymol.cmd", None)


@pytest.fixture
def empty_path(monkeypatch, tmp_path):
    """A PATH with no pymol on it."""
    d = tmp_path / "empty_bin"
    d.mkdir()
    monkeypatch.setenv("PATH", str(d))
    return d


def _fake_pymol(directory, name="pymol"):
    """An executable that records its argv, so the test sees how it was called."""
    exe = directory / name
    record = directory / f"{name}.argv"
    exe.write_text(f'#!/bin/sh\necho "$@" > "{record}"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe, record


def _states(tmp_path):
    return {0: [str(tmp_path / "s0_a.pdb"), str(tmp_path / "s0_b.pdb")],
            1: [str(tmp_path / "s1_a.pdb")]}


def test_absent_pymol_skips_cleanly(no_pymol_module, empty_path, tmp_path, capsys):
    out = tmp_path / "out"
    # Old code: NameError: name 'pymol_executable' is not defined
    visualize_state_ensemble(_states(tmp_path), str(out), "prot", image_size=(10, 10))
    printed = capsys.readouterr().out
    assert "skipping ensemble images" in printed
    script = out / "prot_pymol_script.py"
    assert script.is_file(), "the PyMOL script should still be written for manual use"
    assert str(script) in printed


def test_pymol_on_path_is_run(no_pymol_module, empty_path, tmp_path):
    _, record = _fake_pymol(empty_path)
    out = tmp_path / "out"
    visualize_state_ensemble(_states(tmp_path), str(out), "prot", image_size=(10, 10))
    assert record.is_file(), "pymol on PATH was not executed"
    argv = record.read_text().split()
    assert argv[0] == "-qc"
    assert argv[1] == str(out / "prot_pymol_script.py")


def test_cli_override_is_used_when_not_on_path(no_pymol_module, empty_path, tmp_path):
    elsewhere = tmp_path / "opt_pymol"
    elsewhere.mkdir()
    exe, record = _fake_pymol(elsewhere, name="my-pymol")
    out = tmp_path / "out"
    visualize_state_ensemble(_states(tmp_path), str(out), "prot", image_size=(10, 10),
                             pymol_executable=str(exe))
    assert record.is_file(), "--pymol override was not executed"


def test_resolve_prefers_override_then_path(empty_path, tmp_path):
    assert resolve_pymol_executable() is None
    assert resolve_pymol_executable(None) is None
    on_path, _ = _fake_pymol(empty_path)
    assert resolve_pymol_executable() == str(on_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    override, _ = _fake_pymol(other_dir, name="pymol-2.5")
    assert resolve_pymol_executable(str(override)) == str(override)


def test_bad_override_falls_back_to_path_with_warning(empty_path, tmp_path, capsys):
    assert resolve_pymol_executable(str(tmp_path / "does-not-exist")) is None
    assert "--pymol" in capsys.readouterr().out
    on_path, _ = _fake_pymol(empty_path)
    assert resolve_pymol_executable("no-such-pymol-command") == str(on_path)


def test_pipeline_cli_accepts_pymol(monkeypatch):
    from pygv.pipe.args import parse_pipeline_args
    monkeypatch.setattr(sys, "argv", ["pygvamp", "--traj_dir", "x", "--top", "y.pdb",
                                      "--pymol", "/opt/pymol/bin/pymol"])
    assert parse_pipeline_args().pymol == "/opt/pymol/bin/pymol"
    monkeypatch.setattr(sys, "argv", ["pygvamp", "--traj_dir", "x", "--top", "y.pdb"])
    assert parse_pipeline_args().pymol is None


def test_analysis_args_carry_pymol(tmp_path):
    """The orchestrator hands config.pymol to the analysis phase."""
    from pygv.pipe.master_pipeline import PipelineOrchestrator
    from tests.test_pipeline_integration import _make_config
    cfg = _make_config(tmp_path, traj_dir=str(tmp_path), top=str(tmp_path / "t.pdb"))
    cfg.pymol = "/opt/pymol/bin/pymol"
    orch = PipelineOrchestrator(cfg)
    dirs = orch.setup_experiment_directory()
    args = orch._create_analysis_args(dirs, str(tmp_path / "lag1ns" / "best_model.pt"),
                                      tmp_path / "analysis")
    assert args.pymol == "/opt/pymol/bin/pymol"
