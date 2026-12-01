"""
W1 (fail loudly): required-result failures make the CLI exit non-zero;
optional-output failures are recorded, not swallowed.

At least five failures in this project exited 0 with complete-looking output
(tau=50 Phase-3 exception, no-attention analysis crash, PaiNN NaN masked to
VAMP-2 = 1.0, CUDA OOM, matplotlib get_cmap), because the pipeline caught
`Exception` around training/analysis, printed a line and carried on.

Contract pinned here (claude/TOOL_READINESS_PLAN.md, W1):
  * training, transition matrix, ITS, CK failing -> `pygvamp` exits non-zero,
    pipeline_summary.json says status "failed" and names the error;
  * a PyMOL (optional output) failure -> exit 0, the failure is listed under
    "warnings" in pipeline_summary.json and in the final printed summary;
  * analysis_completed empty -> exit non-zero.

Every test here fails on the pre-W1 code: there main() returned None (exit 0)
after swallowing the failure, run_analysis swallowed ITS/CK errors, and no
"warnings"/"status" were written.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pygv.pipe import master_pipeline as mp


# ---------------------------------------------------------------------------
# CLI-level: main() with the three phases mocked
# ---------------------------------------------------------------------------

def _cli(monkeypatch, tmp_path, *, train=None, analyse=None, extra=()):
    """Run ``pygvamp`` in-process with mocked phases; return (exit_code, summary)."""
    traj = tmp_path / "traj"
    traj.mkdir()
    top = tmp_path / "top.pdb"
    top.write_text("END\n")
    out = tmp_path / "out"

    def fake_prep(args):
        d = Path(args.output_dir) / "prep_x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "dataset_stats.json").write_text(
            json.dumps({"parameters": {"frame_dt_ps": 100.0, "stride": 1}}))
        return str(d)

    def default_train(args, pre_built_model=None):
        return str(Path(args.output_dir) / "best_model.pt")

    def default_analyse(args):
        return {"diagnostic_report": None, "warnings": args.run_warnings}

    monkeypatch.setattr(mp, "validate_lag_times", lambda config, warnings=None: None)
    monkeypatch.setattr(mp, "run_preparation", fake_prep)
    monkeypatch.setattr(mp, "run_training", train or default_train)
    monkeypatch.setattr(mp, "run_analysis", analyse or default_analyse)
    monkeypatch.setattr(sys, "argv", [
        "pygvamp", "--traj_dir", str(traj), "--top", str(top),
        "--output_dir", str(out), "--exp_name", "w1", "--protein_name", "t",
        "--lag_times", "1", "--n_states", "3", "--no_discover_states",
        *extra,
    ])
    code = mp.main()
    summary_path = out / "w1" / "pipeline_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    return code, summary


def test_healthy_run_exits_zero_with_empty_warnings(monkeypatch, tmp_path):
    code, summary = _cli(monkeypatch, tmp_path)
    assert code == 0
    assert summary["status"] == "completed"
    assert summary["analysis_completed"] == ["lag1.0ns_3states"]
    assert summary["warnings"] == []


def test_training_failure_exits_non_zero(monkeypatch, tmp_path):
    def boom(args, pre_built_model=None):
        raise RuntimeError("CUDA out of memory")

    code, summary = _cli(monkeypatch, tmp_path, train=boom)
    assert code == 1, "a training failure must not exit 0"
    assert summary["status"] == "failed"
    assert "CUDA out of memory" in summary["error"]


def test_nan_abort_in_training_exits_non_zero(monkeypatch, tmp_path):
    from pygv.vampnet.nan_guard import NonFiniteTrainingError

    def nan(args, pre_built_model=None):
        raise NonFiniteTrainingError("non-finite in 3 consecutive batches")

    code, summary = _cli(monkeypatch, tmp_path, train=nan)
    assert code == 1
    assert "NonFiniteTrainingError" in summary["error"]


@pytest.mark.parametrize("step", ["transition matrix", "ITS analysis", "CK test"])
def test_required_analysis_failure_exits_non_zero(monkeypatch, tmp_path, step):
    def boom(args):
        raise RuntimeError(f"{step} failed")

    code, summary = _cli(monkeypatch, tmp_path, analyse=boom)
    assert code == 1, f"a {step} failure must not exit 0"
    assert summary["status"] == "failed"
    assert summary["analysis_completed"] == []
    assert step in summary["error"]


def test_failed_run_summary_keeps_what_finished_before_the_failure(monkeypatch, tmp_path):
    calls = []

    def second_fails(args):
        calls.append(args.analysis_dir)
        if len(calls) == 2:
            raise RuntimeError("CK test failed")
        return {"diagnostic_report": None, "warnings": args.run_warnings}

    code, summary = _cli(monkeypatch, tmp_path, analyse=second_fails,
                         extra=("--n_states", "3", "4"))
    assert code == 1
    assert summary["analysis_completed"] == ["lag1.0ns_3states"]
    assert set(summary["trained_models"]) == {"lag1.0ns_3states", "lag1.0ns_4states"}


def test_pymol_failure_exits_zero_with_recorded_warning(monkeypatch, tmp_path, capsys):
    from pygv.utils.run_warnings import record_warning

    def pymol_broken(args):
        record_warning(args.run_warnings, "pymol_state_ensemble",
                       NameError("name 'pymol_executable' is not defined"))
        return {"diagnostic_report": None, "warnings": args.run_warnings}

    code, summary = _cli(monkeypatch, tmp_path, analyse=pymol_broken)
    assert code == 0
    assert summary["status"] == "completed"
    assert summary["warnings"] == [{
        "source": "pymol_state_ensemble",
        "message": "NameError: name 'pymol_executable' is not defined",
        "experiment": "lag1.0ns_3states",
    }]
    out = capsys.readouterr().out
    final = out[out.rindex("PIPELINE COMPLETED"):]
    assert "pymol_state_ensemble" in final, "warning missing from the final summary"


def test_empty_analysis_completed_exits_non_zero(monkeypatch, tmp_path):
    code, summary = _cli(monkeypatch, tmp_path, extra=("--only_analysis",))
    assert code == 1, "a run that analysed nothing must not exit 0"
    assert summary["analysis_completed"] == []
    assert summary["status"] == "failed"


# ---------------------------------------------------------------------------
# run_analysis: ITS / CK / transition matrix raise; optional outputs warn
# ---------------------------------------------------------------------------

@pytest.fixture
def stubbed_analysis(monkeypatch, tmp_path):
    """run_analysis with every heavy step stubbed by a trivial one.

    Returns (run, patch) where run() calls run_analysis and patch(target, fn)
    swaps one step for a failing version.
    """
    import pygv.pipe.analysis as an
    import pygv.utils.analysis as ua
    import pygv.utils.plotting as pl
    import pygv.utils.state_diagnostics as sd
    import pygv.utils.state_merging as sm
    import pygv.utils.its as its
    import pygv.utils.ck as ck
    import pygv.utils.interactive_report as ir
    import torch

    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), size=200).astype(np.float32)
    analysis_dir = tmp_path / "exp" / "analysis" / "lag1ns_3states"
    analysis_dir.mkdir(parents=True)

    report = SimpleNamespace(recommendation="keep", effective_n_states=3,
                             original_n_states=3, eigenvalues=None, gap_ratios=None,
                             eigenvalue_gap_suggestion=None, jsd_matrix=None,
                             merge_groups=[], summary=lambda: "report")
    noop = lambda *a, **k: None
    dataset = SimpleNamespace(_infer_timestep=lambda timestep_override_ns=None: 1000.0)
    state = {"probs": probs}

    stubs = [
        (an, "get_model_and_traj_directory", lambda args: {
            "model_path": "m.pt", "traj_dir": str(tmp_path), "top_file": "t.pdb",
            "analysis_dir": str(analysis_dir)}),
        (an, "load_model", lambda path, args, device: torch.nn.Linear(2, 2)),
        (an, "create_dataset_and_loader", lambda args: (dataset, None, [len(probs)])),
        (an, "create_kinetics_loader", lambda dataset, args: (None, [len(state["probs"])])),
        (an, "analyze_vampnet_outputs", lambda **k: (state["probs"], None, None, None)),
        (an, "plot_transition_probabilities", noop),
        (an.md, "load", lambda *a, **k: SimpleNamespace(topology=None)),
        (an, "extract_residue_indices_from_selection", lambda **k: ([], [])),
        (an, "calculate_state_edge_attention_maps", lambda **k: (None, None)),
        (an, "generate_state_structures", lambda **k: {}),
        (an, "visualize_state_ensemble", noop),
        (an, "plot_state_network", noop),
        (ua, "calculate_transition_matrices",
         lambda **k: (np.full((3, 3), 1 / 3), None)),
        (sd, "recommend_state_reduction", lambda **k: report),
        (sm, "save_merge_report", lambda **k: str(analysis_dir / "r.json")),
        (pl, "plot_eigenvalue_spectrum", noop),
        (pl, "plot_jsd_heatmap", noop),
        (pl, "plot_diagnostic_summary", noop),
        (its, "analyze_implied_timescales", noop),
        (ck, "run_ck_analysis", noop),
        (ir, "generate_merged_interactive_report", lambda **k: None),
    ]
    for mod, name, fn in stubs:
        monkeypatch.setattr(mod, name, fn)

    modules = {"analysis": an, "utils.analysis": ua, "plotting": pl, "its": its,
               "ck": ck, "interactive_report": ir}

    def patch(module, name, fn):
        monkeypatch.setattr(modules[module], name, fn)

    def run():
        args = SimpleNamespace(
            cpu=True, batch_size=8, timestep=None, lag_time=1.0, stride=1,
            protein_name="t", selection="all", top="t.pdb", traj_dir=str(tmp_path),
            file_pattern="*.xtc", viz_topology=None, population_threshold=0.02,
            jsd_threshold=0.05)
        return an.run_analysis(args)

    run.state = state
    return run, patch


def _raise(msg):
    def f(*a, **k):
        raise RuntimeError(msg)
    return f


def test_stubbed_analysis_runs_clean(stubbed_analysis):
    run, _ = stubbed_analysis
    assert run()["warnings"] == []


@pytest.mark.parametrize("module,name,label", [
    ("its", "analyze_implied_timescales", "ITS"),
    ("ck", "run_ck_analysis", "CK"),
])
def test_its_and_ck_failures_propagate(stubbed_analysis, module, name, label):
    # RuntimeError (RequiredResultError's base) so the old code fails with
    # DID NOT RAISE rather than an ImportError.
    run, patch = stubbed_analysis
    patch(module, name, _raise("singular matrix"))
    with pytest.raises(RuntimeError, match=f"{label}.*singular matrix"):
        run()


def test_transition_matrix_failure_propagates(stubbed_analysis):
    run, patch = stubbed_analysis
    patch("utils.analysis", "calculate_transition_matrices", _raise("bad counts"))
    with pytest.raises(RuntimeError, match="bad counts"):
        run()


def test_nan_state_assignments_are_refused(stubbed_analysis):
    run, _ = stubbed_analysis
    run.state["probs"] = run.state["probs"].copy()
    run.state["probs"][5] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        run()


@pytest.mark.parametrize("module,name,source", [
    ("analysis", "visualize_state_ensemble", "pymol_state_ensemble"),
    ("interactive_report", "generate_merged_interactive_report", "interactive_report"),
    ("plotting", "plot_jsd_heatmap", "diagnostic_plots"),
])
def test_optional_output_failure_is_recorded_not_raised(stubbed_analysis, module, name, source):
    run, patch = stubbed_analysis
    patch(module, name, _raise("no display"))
    results = run()
    assert [w["source"] for w in results["warnings"]] == [source]
    assert "no display" in results["warnings"][0]["message"]


# ---------------------------------------------------------------------------
# orchestrator helpers: corrupt bookkeeping files are not silently ignored
# ---------------------------------------------------------------------------

def _orch(tmp_path):
    from pygv.config.base_config import BaseConfig
    cfg = BaseConfig()
    cfg.output_dir = str(tmp_path)
    cfg.cache = False
    return mp.PipelineOrchestrator(cfg)


def test_corrupt_dataset_stats_raises(tmp_path):
    (tmp_path / "dataset_stats.json").write_text("{not json")
    with pytest.raises(RuntimeError, match="dataset_stats.json"):
        _orch(tmp_path)._load_prep_stats(str(tmp_path))


def test_corrupt_analysis_marker_raises(tmp_path):
    """An unreadable marker used to return a stub with no verdict, silently
    disabling the retrain loop for that experiment."""
    (tmp_path / mp.ANALYSIS_MARKER).write_text("{not json")
    with pytest.raises(RuntimeError, match="analysis marker"):
        _orch(tmp_path)._restore_analysis_result(tmp_path)


def test_corrupt_training_marker_is_recorded_as_warning(tmp_path):
    (tmp_path / "training_complete.json").write_text("{not json")
    orch = _orch(tmp_path)
    assert orch._read_training_marker(tmp_path) is None
    assert [w["source"] for w in orch.warnings] == ["training_marker_unreadable"]


def test_analysis_marker_round_trips_warnings(tmp_path):
    """Resume must not drop the optional-output warnings of a skipped analysis."""
    orch = _orch(tmp_path)
    orch._write_analysis_marker(tmp_path, "lag1ns_3states", "m.pt", {
        "diagnostic_report": None,
        "warnings": [{"source": "pymol_state_ensemble", "message": "x"}]})
    fresh = _orch(tmp_path)
    fresh._restore_analysis_result(tmp_path)
    assert fresh.warnings == [{"source": "pymol_state_ensemble", "message": "x",
                               "experiment": "lag1ns_3states"}]


# ---------------------------------------------------------------------------
# preparation: report cluster structures are optional output
# ---------------------------------------------------------------------------

def test_cluster_structure_failure_is_recorded(monkeypatch, tmp_path):
    import pygv.pipe.preparation as prep

    sink = []
    monkeypatch.setattr(prep, "generate_cluster_structures", _raise("bad frame"))

    class FakeDiscovery:
        chosen_source = "umap_2"
        sweep_results = {"umap_2": {}}
        silhouette_scores = {2: 0.5}
        best_k = 2
        elbow_k = 2

        def __init__(self, **k):
            pass

        def fit(self, ds):
            pass

        def plot_results(self, d):
            pass

        def get_recommended_n_states(self):
            return 2

        def get_embeddings(self):
            return np.zeros((4, 2))

    import pygv.clustering.state_discovery as sdm
    monkeypatch.setattr(sdm, "StateDiscovery", FakeDiscovery)
    dataset = SimpleNamespace(get_frames_dataset=lambda return_pairs=False: [])
    args = SimpleNamespace(g2v_embedding_dim=8, g2v_max_degree=1, g2v_epochs=1,
                           max_states=3, min_states=2, run_warnings=sink)
    paths = {"state_discovery_dir": str(tmp_path)}
    result = prep.run_state_discovery(dataset, args, paths)
    assert result["recommended_n_states"] == 2
    assert [w["source"] for w in sink] == ["state_discovery_cluster_structures"]


@pytest.mark.parametrize("module,wrapper,inner,label", [
    ("its", "analyze_implied_timescales", "get_its", "ITS"),
    ("ck", "run_ck_analysis", "get_ck_test", "CK"),
])
def test_failure_inside_kinetics_wrapper_propagates(stubbed_analysis, monkeypatch,
                                                    module, wrapper, inner, label):
    """Inject below the wrapper: a wrapper that catches and returns None
    (as analyze_implied_timescales used to) must not hide the failure."""
    import importlib
    run, patch = stubbed_analysis
    # The fixture stubbed the wrapper; reloading restores the real one in the
    # same module object, so patching ``inner`` there is what the wrapper calls.
    real = importlib.reload(importlib.import_module(f"pygv.utils.{module}"))
    patch(module, wrapper, getattr(real, wrapper))
    monkeypatch.setattr(real, inner, _raise("singular matrix"))
    with pytest.raises(RuntimeError, match=f"{label}.*singular matrix"):
        run()
