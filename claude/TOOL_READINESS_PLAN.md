# Making PyGVAMP a usable tool — workstreams

Written 2026-12-01, to be executed as a multi-agent workflow. Each workstream is
self-contained: scope, files, acceptance criteria. Dependencies are stated
explicitly; everything without one can run in parallel.

**Ground rules for every workstream**
- Done = acceptance criteria met **and** `pytest tests/ -q -m "not integration"
  --ignore=tests/test_phase5_integration.py --ignore=tests/test_pipeline_integration.py`
  green. Baseline before this plan: 744 passed, 0 failed, 2 skipped, 2 xfailed
  (cluster login node, CPU, matplotlib 3.11, 2026-12-01).
- Every behaviour change ships with a test that fails on the old code (as
  `tests/test_matplotlib_compat.py` and `tests/test_kinetics_calibration.py` do).
- Do not change training numerics. Category 1/2 results must stay reproducible;
  anything touching `pygv/vampnet/`, `pygv/scores/`, `pygv/encoder/` needs an
  explicit justification and a before/after VAMP-2 check on one seed.
- Two machines must keep working: hugin (module `pygvamp/1.0.0`, recent torch) and
  the university cluster (CentOS 7, glibc 2.17, torch 2.5.1, venv, matplotlib 3.11).

---

## W1 — Fail loudly (highest priority)

**Problem.** At least five failures exited 0 with complete-looking output
(τ=50 Phase-3 exception, no-attention analysis crash, PaiNN NaN masked to
VAMP-2 = 1.0, CUDA OOM, matplotlib `get_cmap`). `master_pipeline.py` has 12
`except Exception` blocks, `pipe/analysis.py` 7; most print a warning and continue.
`cluster_scripts/unicluster/audit.sh` exists only because exit codes lie.

**Scope.**
- Classify every `except Exception` in `pygv/pipe/` as *optional output*
  (PyMOL images, interactive report, attention PNGs → may warn and continue) or
  *required result* (training, transition matrix, ITS, CK, state assignments,
  diagnostics → must fail).
- Required-result failures propagate; the CLI exits non-zero.
- Optional-output failures are collected and written to
  `pipeline_summary.json` under `"warnings"`, and printed in a final summary.
- `analysis_completed` stays, and the run exits non-zero if it is empty.
- NaN guard (`vampnet.py`, the NaN→1e-6 rewrite): count NaN batches, abort
  training past a threshold (default: any NaN in 3 consecutive batches) and exit
  non-zero. A NaN-masked run must never reach VAMP-2 = 1.0 silently.

**Acceptance.** Tests that inject a failure into ITS / CK / transition matrix /
training and assert a non-zero exit; a test that a PyMOL failure still exits 0
with a recorded warning; the audit script's checks become redundant (keep the
script, but it should never be the only thing that catches a failure).

## W2 — Packaging and install

**Problem.** README install section is stale and machine-specific: hardcoded
`PYTHONPATH=/home/iwe81/...`, `pip install -e .` followed by `pip uninstall pygv`,
references to `area52/` (does not exist), rdkit/openbabel/dockstring (unused),
pinned conda channels; `requirements.txt` and `setup.py` disagree (setup lacks
torch/torch_geometric entirely).

**Scope.**
- `pyproject.toml` (PEP 621), version ranges not pins: python ≥3.10,
  torch ≥2.5, torch_geometric ≥2.5, numpy ≥1.26, matplotlib ≥3.7, mdtraj,
  scipy, pandas, scikit-learn, gensim, pyyaml, sympy, jinja2, tqdm, joblib.
  Extras: `[umap]`, `[pymol]` (documented as optional, not pip-installable
  everywhere), `[test]`, `[docs]`.
- No dependency on torch_scatter & friends (the pure-torch fallback is complete
  since 8f9ef7b) — verify and state it.
- Console entry point `pygvamp` (exists) plus `python -m pygv` working.
- Remove `setup.py` / `requirements.txt` or reduce to thin shims.
- `module/install_module.sh` keeps working against the new build (hugin).

**Acceptance.** `pip install .` into a fresh venv on both machines gives a
working `pygvamp --help` and `python -c "import pygv"` from outside the repo;
documented in README; `environment.txt` either regenerated or removed.

## W3 — CI matrix

**Problem.** No CI. The matplotlib bug passed the suite on both machines because
nothing ran the code under a different matplotlib.

**Scope.** GitHub Actions (repo is `elgetilab/PyGVAMP`), CPU-only:
- python 3.10 / 3.12; torch 2.5.1 (the cluster's ceiling) and latest;
  matplotlib oldest-supported and latest; numpy 1.26 and 2.x.
- Fast suite only (`-m "not integration"`, the two data-bound files ignored).
- `pip install .` from the built wheel, not editable, so packaging breaks fail CI.
- Cache pip; keep the matrix ≤ 6 jobs.

**Depends on:** W2 (installs from pyproject).
**Acceptance.** Green badge on `main`; a deliberately reintroduced `cm.get_cmap`
fails at least one matrix cell.

## W4 — Test hygiene

- `tests/test_vampnet_model.py::TestGradientFlow::test_gradient_flow_to_{encoder,classifier}`
  use `loss = probs.sum()`, which is constant (softmax rows sum to 1) — gradient
  is mathematically zero, tests pass only by rounding. Use a non-constant loss
  (`probs[:, 0].sum()` or the actual VAMP loss).
- `tests/test_vamp_score_ceiling.py::test_projection_is_lossless_on_well_conditioned_data[*-VAMP1]`
  compares float32 scores near 4.0 at abs 1e-4; fails on GPU nodes at ~5e-4.
  Compute in float64 or use a relative tolerance justified by float32 eps.
- Integration tests (`test_phase5_integration.py`, `test_pipeline_integration.py`)
  hardcode `/mnt/hdd` data paths: switch to an env var
  (`PYGV_TEST_DATA`) and skip cleanly when unset; ship a tiny synthetic or
  mdshare-alanine fixture so at least one end-to-end run is in CI.

**Acceptance.** Fast suite green on the cluster GPU node (it currently fails 3 there),
integration tests skip with a clear reason off-hugin.

## W5 — Analysis output format and size

**Problem.** Analysis writes ~100,000 files per seed (`edge_attentions/attention_NNNNN.npy`,
`edge_indices/edge_indices_NNNNN.npy`, one per frame, in `pygv/utils/analysis.py`
`analyze_vampnet_outputs`). Shared filesystems (BeeGFS on the cluster) are
inode- and metadata-bound; this also makes copying a run painful. The `:05d`
naming silently breaks ordering above 99,999 frames.

**Scope.** One compressed container per artifact (`edge_attentions.npz` with a
ragged layout: concatenated values + offsets), readers updated
(`interactive_report._load_analysis_artifacts`, anything else that globs those
dirs), a backwards-compatible reader for old per-file runs.

**Acceptance.** < 100 files per analysis directory; interactive report renders
from both old and new layouts; round-trip test.

## W6 — Correctness debt found in passing

- `pygv/utils/plotting.py:1497`: `pymol_executable` is never defined →
  `NameError`, caught and printed as "PyMOL visualization skipped". PyMOL
  images have never been produced through that path. Resolve via
  `shutil.which('pymol')` (+ `--pymol` CLI override), skip cleanly when absent.
- ITS lag grid in post-training analysis (`training.py`, `max_tau` loop) uses
  integer ns from 1 regardless of the frame timestep; lags shorter than one
  frame round to lag 0 (identity Koopman → infinite ITS). Build the grid in
  frames.
- `--continuous` default is True: for datasets of independent trajectories
  (Aβ42: 5119 runs) training pairs and (before the 2026-12-01 fix) kinetics
  crossed trajectory seams. Decide whether the default should be inferred
  (e.g. many files with restarting time stamps) or at least warned about.

## W7 — Documentation

- README rewrite: what PyGVAMP is, install (from W2), 10-minute quickstart,
  the three run modes (standard, reversible, multi-lag/auto-discovery), output
  layout, how to read `pipeline_summary.json`, known caveats (VAMP-2 ceiling = k,
  estimator choice, timestep override for DESRES).
- Tutorial on alanine dipeptide (public via mdshare; `cluster_scripts/download_alanine.sh`
  exists) running end to end on CPU in minutes.
- Sphinx skeleton exists (`docs/conf.py`); API docs for the public entry points only.
- Speed claim: README says "up to 50x" vs the original GraphVAMPNet — measure it
  (same system, same hardware, epoch wall time) or remove it.

**Depends on:** W2 (install instructions), W1 (exit-code semantics to document).

---

## Suggested workflow shape

Parallel: W1, W2, W4, W5, W6. Then W3 (needs W2) and W7 (needs W1, W2).
One verification agent per workstream re-runs its acceptance criteria
independently of the implementing agent. Merge order: W4 → W6 → W1 → W5 → W2 → W3 → W7
(smallest, least conflicting first; W1 and W5 both touch `pipe/analysis.py`).
