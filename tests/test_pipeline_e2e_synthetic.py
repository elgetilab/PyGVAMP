"""Self-contained end-to-end pipeline run on synthetic data (W4).

Every other end-to-end test needs real trajectories ($PYGV_TEST_DATA) and so
never runs in CI. This one writes a tiny two-state Calpha system (PDB + DCD,
tests/synthetic_md.py) into tmp_path and runs preparation -> training ->
analysis -> pipeline_summary.json on CPU in about a minute (most of it
matplotlib rendering in analysis). It is NOT
marked ``integration``: it is part of the fast suite on purpose.

The frame spacing is 5 ns, coarser than the 1 ns start of the old integer-ns
post-training ITS grid, so the run also checks end to end that no ITS lag rounds
to 0 frames (the old grid's first lag was round(1/5) = 0 frames).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic_md import write_two_state_system
from tests.test_pipeline_integration import (
    _assert_analysis_outputs, _assert_pipeline_summary, _assert_preparation_outputs,
    _assert_training_outputs, _make_config,
)

FRAME_NS = 5.0
LAG_NS = 10.0  # 2 frames


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory, request):
    from pygv.pipe.master_pipeline import PipelineOrchestrator

    # One DataLoader worker is plenty for 300 frames (available_cpus() honours
    # SLURM_CPUS_PER_TASK; without it the library now caps workers itself).
    mp = pytest.MonkeyPatch()
    mp.setenv("SLURM_CPUS_PER_TASK", "1")
    request.addfinalizer(mp.undo)

    root = tmp_path_factory.mktemp("e2e")
    top, _, _ = write_two_state_system(root / "md", n_files=2, n_frames=150, n_res=8)
    config = _make_config(
        root / "out", traj_dir=str(root / "md"), top=top, file_pattern="*.dcd",
        selection="all", stride=1, lag_time=LAG_NS, encoder_type="schnet",
        n_states=2, epochs=2, timestep=FRAME_NS, continuous=False,
    )
    config.n_neighbors = 3
    config.batch_size = 16
    config.max_retrains = 0  # one training pass, no diagnostic-driven retrain
    config.seed = 0

    results = PipelineOrchestrator(config).run_complete_pipeline()
    assert results is not None, "pipeline returned None"
    return results


def test_all_phases_produce_their_outputs(pipeline_run):
    exp_dir = str(pipeline_run["experiment_dir"])
    assert len(pipeline_run["trained_models"]) >= 1
    _assert_preparation_outputs(os.path.join(exp_dir, "preparation"))
    _assert_training_outputs(os.path.join(exp_dir, "training"))
    _assert_analysis_outputs(os.path.join(exp_dir, "analysis"))
    _assert_pipeline_summary(exp_dir)


def test_summary_records_the_run(pipeline_run):
    with open(Path(pipeline_run["experiment_dir"]) / "pipeline_summary.json") as f:
        summary = json.load(f)
    assert summary["config"]["timestep"] == FRAME_NS
    assert summary["config"]["continuous"] is False


def test_post_training_its_lags_are_whole_frames(pipeline_run):
    training = Path(pipeline_run["experiment_dir"]) / "training"
    its_files = sorted(training.rglob("*_its_data.npz"))
    assert its_files, f"no post-training ITS data under {training}"
    data = np.load(its_files[0])
    lag_frames = np.asarray(data["lag_times"]) / FRAME_NS
    assert lag_frames.min() >= 1 - 1e-9, (
        f"ITS lag shorter than one frame: {data['lag_times'][:5]} ns at {FRAME_NS} ns/frame"
    )
    assert np.allclose(lag_frames, np.round(lag_frames)), "ITS lag not a whole frame count"
    assert not np.isinf(data["its"]).any(), "infinite ITS (a lag rounded to 0 frames)"


def test_fullframe_rerun_driver_reanalyses_without_touching_analysis(pipeline_run):
    """cluster_scripts/rerun_analysis_fullframe.py re-analyses a finished run
    from its own config.yaml into analysis_fullframe/, leaving analysis/ alone."""
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "rerun_ff", root / "cluster_scripts" / "rerun_analysis_fullframe.py")
    rerun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rerun)

    exp_dir = Path(pipeline_run["experiment_dir"])
    before = {p: p.stat().st_mtime_ns for p in (exp_dir / "analysis").rglob("*") if p.is_file()}

    assert rerun.main([str(exp_dir)]) == 0
    markers = list((exp_dir / "analysis_fullframe").glob(f"*/{rerun.MARKER}"))
    assert len(markers) == len(pipeline_run["trained_models"])
    m = json.loads(markers[0].read_text())
    assert m["n_kinetics_frames"] == 300  # every frame of both trajectories
    assert m["lag_time_ns"] == LAG_NS
    assert (markers[0].parent / "kinetics_probs.npz").exists()
    assert m["its"] and len(m["its"]["lag_times_ns"]) > 0

    after = {p: p.stat().st_mtime_ns for p in (exp_dir / "analysis").rglob("*") if p.is_file()}
    assert after == before

    # A finished analysis is skipped on the next call.
    t = markers[0].stat().st_mtime_ns
    assert rerun.main([str(exp_dir)]) == 0
    assert markers[0].stat().st_mtime_ns == t


def test_fullframe_rerun_driver_after_moving_the_data(pipeline_run):
    """--path_map finds moved trajectories and reuses the run's dataset cache
    (whose name hashes the old absolute paths) through a link."""
    import importlib.util
    import shutil
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "rerun_ff2", root / "cluster_scripts" / "rerun_analysis_fullframe.py")
    rerun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rerun)

    exp_dir = Path(pipeline_run["experiment_dir"])
    # The fixture runs without a cache; give the run one, built in place.
    cache = exp_dir / "cache"
    cache.mkdir(exist_ok=True)
    assert rerun.main([str(exp_dir), "--out_subdir", "analysis_cached"]) == 0
    built = [p for p in cache.glob("*.pkl") if not p.is_symlink()]
    assert len(built) == 1

    old = exp_dir.parents[1] / "md"
    new = exp_dir.parents[1] / "md_moved"
    shutil.copytree(old, new)
    shutil.rmtree(old)
    try:
        assert rerun.main([str(exp_dir), "--out_subdir", "analysis_moved",
                           "--path_map", f"{old}={new}"]) == 0
    finally:
        shutil.copytree(new, old)
    markers = list((exp_dir / "analysis_moved").glob(f"*/{rerun.MARKER}"))
    assert markers and json.loads(markers[0].read_text())["n_kinetics_frames"] == 300
    links = [p for p in cache.glob("*.pkl") if p.is_symlink()]
    assert len(links) == 1 and links[0].resolve() == built[0].resolve()
    assert links[0].name != built[0].name
