"""Self-contained end-to-end pipeline run on synthetic data (W4).

Every other end-to-end test needs real trajectories ($PYGV_TEST_DATA) and so
never runs in CI. This one writes a tiny two-state Calpha system (PDB + DCD,
tests/synthetic_md.py) into tmp_path and runs preparation -> training ->
analysis -> pipeline_summary.json on CPU in well under a minute. It is NOT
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

    # Training's DataLoader takes available_cpus() workers, i.e. os.cpu_count()
    # outside SLURM - dozens of processes on a shared login node or CI runner,
    # for a dataset of 300 frames. available_cpus() honours SLURM_CPUS_PER_TASK.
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
