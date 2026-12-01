# PyGVAMP

Graph VAMPNets for molecular dynamics, built on PyTorch Geometric.

PyGVAMP learns a small number of metastable states from MD trajectories. Each
frame becomes a k-nearest-neighbour graph of selected atoms. A graph encoder
(SchNet by default; GIN, ML3, PaiNN and Meta are also available) feeds a
softmax classifier, and the whole network is trained on the VAMP-2 score of
time-lagged frame pairs. The trained model is then used to compute state
populations, a transition matrix, implied timescales (ITS), Chapman–Kolmogorov
(CK) tests, representative structures, edge-attention maps and an interactive
HTML report.

It reimplements [GraphVAMPNet](https://github.com/ghorbanimahdi73/GraphVampNet)
(Ghorbani et al. 2022) and adds a reversible variant after RevGraphVAMP
(Huang et al. 2024). How fast it is compared with the original GraphVAMPNet has
**not been measured**. Earlier versions of this README said "up to 50x" with no
benchmark behind the number, so the claim was removed. The measurement is listed
in [`NEXT_STEPS.md`](NEXT_STEPS.md).

**Status.** This is research code under active development and `main` can
change at any time. No stable release has been made. The reproduction and
comparison results from the current campaign are in [`RESULTS.md`](RESULTS.md).

- [Install](#install)
- [Quickstart](#quickstart) and the [alanine dipeptide tutorial](docs/tutorial_alanine.md)
- [Run modes](#run-modes)
- [Output layout](#output-layout)
- [Did the run actually work? Exit codes and `pipeline_summary.json`](#did-the-run-actually-work)
- [Known caveats](#known-caveats)
- [Tests and CI](#tests-and-ci)

---

## Install

You need Python ≥ 3.10. The package is defined in [`pyproject.toml`](pyproject.toml)
(PEP 621). It has no `setup.py` and no `requirements.txt`.

```bash
python -m venv pygv-env && source pygv-env/bin/activate

# 1. Install torch first, with the CUDA (or CPU) build that fits your machine.
#    pip would otherwise pick a default build. torch >= 2.5 is required.
#    The right index URL for your CUDA version is on https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only example

# 2. Install PyGVAMP from a checkout (not editable, so you run what was packaged)
git clone https://github.com/elgetilab/PyGVAMP.git
pip install ./PyGVAMP

# Optional extras
pip install "./PyGVAMP[umap]"   # UMAP projections (t-SNE/PCA fallback without it)
pip install "./PyGVAMP[test]"   # pytest, to run the suite
pip install "./PyGVAMP[docs]"   # sphinx, to build docs/
```

Check it from outside the repository:

```bash
cd /tmp && pygvamp --help && python -m pygv --help && python -c "import pygv; print(pygv.__version__)"
```

What gets installed:

- **Dependencies are ranges, not pins:** torch ≥ 2.5, torch_geometric ≥ 2.5,
  numpy ≥ 1.26, matplotlib ≥ 3.7, plus mdtraj, scipy, pandas, scikit-learn,
  gensim, pyyaml, sympy, jinja2, tqdm and joblib.
- **No torch_scatter / torch_sparse / torch_cluster / pyg_lib needed.** pygv
  uses them if they are installed. Without them it uses a pure-torch fallback
  (`pygv/utils/alternative_torch_scatter.py`). `tests/test_packaging.py`
  checks both behaviours.
- **PyMOL is optional** and is not pip-installable everywhere. Use
  `conda install -c conda-forge pymol-open-source`. Without PyMOL, analysis
  writes `.pml`/`.py` scripts instead of rendered images, and the rest of the
  analysis is unaffected.
- **Entry points.** The `pygvamp` console script and `python -m pygv` run the
  same thing. `run_pipeline.py` in the repo root is a thin wrapper around them.

On machines with old glibc (for example CentOS 7) the newest torch wheels will
not load, so stay on torch 2.5.1. For editable development installs, use
`pip install -e ".[test]"`. To install a shared Environment Module on a cluster,
see `module/install_module.sh`.

## Quickstart

```bash
pygvamp \
    --traj_dir data/ --top data/topology.pdb --file_pattern '*.xtc' \
    --protein_name myprotein --output_dir runs --exp_name first_try \
    --selection 'name CA' --stride 10 --timestep 0.2 \
    --lag_times 20 --n_states 5 --no_discover_states \
    --preset medium_schnet --epochs 50 --cache
```

This writes `runs/first_try/`, described under [Output layout](#output-layout).
`pygvamp --help` lists every flag. `--dry_run` prints the planned experiments
and stops. `--validate_only` checks the topology, trajectories and lag times
and stops.

The **[alanine dipeptide tutorial](docs/tutorial_alanine.md)** uses public data
and runs on a CPU. Download, training and analysis take about 10 minutes. The
optional state-discovery step takes about 50 minutes. It was tested on a CPU
login node.

Important flags:

| Flag | Meaning |
|---|---|
| `--preset` | `{small,medium,large}_{schnet,meta,ml3,gin}`. `--model {schnet,gin,ml3,painn,meta}` gives an encoder's defaults without a size preset. Individual flags override either. |
| `--selection` | MDTraj selection; one graph node per selected atom |
| `--stride` | keep every n-th frame when building the dataset |
| `--timestep` | physical time between saved frames, in **ns** (see caveats) |
| `--lag_times` | one or more lag times in ns. Each must be a whole number of (strided) frames |
| `--n_states` | one or more k values. If omitted, state discovery chooses k |
| `--no_continuous` | do not form time-lagged pairs across trajectory-file boundaries. Use this for independent trajectories |
| `--cache` | keep the preprocessed graph dataset for re-use |
| `--exp_name` | fixed experiment directory name, so a rerun or requeue reuses finished phases |
| `--cpu` | force CPU even if CUDA is visible |

## Run modes

### Standard (fixed k)

Pass `--n_states K --no_discover_states`. Add `--max_retrains 0` to train exactly
that k. Without it, the diagnostic retrain loop described below can still train
smaller models after analysis.

### Automatic state discovery and the retrain loop (default)

If `--n_states` is not given, the preparation phase embeds frames with
Graph2Vec and runs a clustering sweep (KMeans/GMM; silhouette, elbow, BIC, AIC)
over raw, UMAP and t-SNE embeddings. It recommends the largest k among those
metrics, because states can be merged later but cannot be split.
`--min_states`/`--max_states` bound the sweep.

After each analysis, a state diagnostic checks three things: the eigenvalue gap,
underpopulated states (`--population_threshold`, default 0.02) and redundant
states by Jensen–Shannon divergence (`--jsd_threshold`, default 0.05). If it
recommends fewer states, the pipeline retrains at that k and writes the result
to `lag<τ>ns_<k>states_retrained[N]`. This is controlled by:

- `--max_retrains N` (default 5; `0` disables the loop),
- the convergence check (stop as soon as the recommended k equals the k just
  trained; `--no_convergence_check` turns it off),
- warm start (default on: keep the encoder and embedding and swap only the
  classifier head; `--no_warm_start_retrains` rebuilds the model from scratch).

### Multi-lag sweeps

```bash
pygvamp ... --lag_times 1 5 10 20 --n_states 4 6 --timestep 0.25 --auto_stride
```

This trains every (lag, k) combination as its own experiment.
`--auto_stride` subsamples each lag separately with stride
`max(1, floor(τ / (10 · frame_dt)))` on top of `--stride`. It needs a known
frame time: either `--timestep`, or a preparation run that recorded
`frame_dt_ps` in `dataset_stats.json`. If neither is available, it exits with
an error.

### Reversible (RevGraphVAMP)

`--reversible` learns a transition matrix that satisfies detailed balance by
construction. By default it trains with a single-phase likelihood loss.
`--reversible --rev_three_phase` runs the RevGraphVAMP schedule (Huang 2024)
instead:

1. χ trained with VAMP-2 (`--epoch_chi`, `--lr_chi`),
2. χ frozen while the U/S modules are trained with VAMP-E (`--epoch_us`, `--lr_us`),
3. everything trained with VAMP-E (`--epoch_all`, `--lr_all`).

`cluster_scripts/alanine_rev_v1_array.sh` contains the exact alanine
reproduction command.

### Resuming and re-analysing

- `--exp_name NAME` makes the experiment directory deterministic. A second run
  with the same name skips training and analysis that have completion markers.
  Preparation runs again; with `--cache` it reuses the preprocessed graphs.
- `--resume NAME` (resolved relative to `--output_dir`) or `--resume auto`
  (the newest `exp_*`) continues an existing experiment. With `--save_every N`,
  adding `--resume_training` resumes an interrupted model from its optimizer
  and RNG state.
- `--resume NAME --only_analysis` re-runs only the analysis. **Repeat the full
  original command** and replace `--exp_name NAME` with these two flags. Also
  delete the old `analysis/<exp>/analysis_complete.json` first, otherwise the
  analysis is skipped as already complete. The full command matters for two
  reasons:
  - The analysis rebuilds the graphs from the command-line flags, not from the
    experiment's `config.yaml`. A different `--n_neighbors`, `--selection` or
    `--stride` feeds the trained model graphs it was not trained on. The output
    is then wrong but looks complete, and the run exits 0 (see the tutorial,
    step 9).
  - `--epochs` must match: a finished model only counts if its recorded epoch
    budget is at least the requested one.

## Output layout

```
<output_dir>/<exp_name or exp_<protein>_<timestamp>>/
├── config.yaml                       full resolved configuration
├── pipeline_summary.json             see below
├── <protein>_interactive_report.html merged report over all analysed models
├── logs/log_<timestamp>.txt          everything printed to stdout/stderr
├── preparation/prep_<timestamp>/
│   ├── dataset_stats.json            frames, atoms, frame_dt_ps, stride, state_discovery
│   ├── prep_config.json, topology.pdb, visualization_topology.pdb
│   └── cache/vampnet_data_*.pkl      preprocessed graphs (with --cache)
├── training/lag<τ>ns_<k>states/<timestamp>/
│   ├── config.txt
│   ├── models/best_model.pt          best validation score (used for analysis)
│   ├── models/final_model.pt
│   ├── models/training_complete.json completion marker: best_score, best_epoch, epochs
│   ├── models/transformed_traj.npz, embeddings.npz, edge_attentions.npz, edge_indices.npz
│   └── plots/vamp_scores.png, implied_timescales/, chapman_kolmogorov/
└── analysis/lag<τ>ns_<k>states/
    ├── analysis_complete.json        completion marker + diagnostic verdict
    ├── <protein>_state_diagnostics.json, *_eigenvalue_spectrum.png, *_jsd_heatmap.png
    ├── <protein>_transition_matrix_{all,no_self}_lag<τ>ns.{csv,png}
    ├── <protein>_state_populations.npy, *_state_counts.txt, *_state_network_lag<τ>.png
    ├── implied_timescales/           *_its_data.npz, *_its_summary.txt, plot
    ├── chapman_kolmogorov/           CK test plots
    ├── state_<i>/                    10 representative PDBs + average structure per state
    ├── state_<i>_attention/          the same, B-factor coloured by attention, .pml views
    ├── <protein>_state_<i>_attention.png, *_residue_attention_*.png
    ├── transformed_traj.npz          per-frame state probabilities
    ├── embeddings.npz, segment_lengths.npy, metadata.txt
    └── edge_attentions.npz, edge_indices.npz
```

- Per-frame edge attentions and indices are stored as **one compressed ragged
  container each** (`values` + `offsets` + `present`), not one `.npy` per
  frame. Read them with `pygv.utils.ragged_io.load_edge_artifacts`, which also
  reads the older per-file `edge_attentions/` directories.
- Analysis runs on at most `analysis_max_frames` (50k) frames. These are taken
  as contiguous blocks that do not cross a trajectory boundary (with
  `--no_continuous`).
  `segment_lengths.npy` records the blocks, so anything that recomputes
  kinetics from saved probabilities can respect them.
- The validation VAMP score used for model selection is in
  `training_complete.json` as `best_score`. That is the *concatenated*
  estimator. The training log prints the per-batch estimator next to it on
  every epoch (`Val VAMP: concat=… perbatch=…±…`).

## Did the run actually work?

**`pipeline_summary.json`** has four keys:

```json
{
  "timestamp": "...",
  "config": { "...": "the full resolved configuration" },
  "trained_models": { "lag0.1ns_4states": "runs/.../models/best_model.pt" },
  "analysis_completed": ["lag0.1ns_4states"]
}
```

A run is complete when every key in `trained_models` also appears in
`analysis_completed`, and each `training/*/*/models/training_complete.json` and
`analysis/*/analysis_complete.json` exists.

**Exit codes do not prove success on the current code.** The pipeline exits
non-zero for:

- bad arguments (exit 2),
- input validation failures: unsupported topology format, no trajectory files,
  a lag time that is not a whole number of frames, `--resume_training` without
  `--save_every`, inconsistent `--distance_min/max`,
- `--auto_stride` without a known frame time,
- an exception in the preparation phase.

The pipeline exits **0** in these cases even though results are missing:

- a model failed to train (`Training failed: …` in the log),
- an analysis failed (`Analysis failed: …`),
- a retrain round failed,
- no trained models were found (`No trained models found. Run training first.`).

So after every run, check `analysis_completed` (an empty list means nothing was
analysed) and grep the log for `failed`. `cluster_scripts/unicluster/audit.sh`
automates these checks for seed arrays. Making required failures exit non-zero
is workstream W1 of
[`claude/TOOL_READINESS_PLAN.md`](claude/TOOL_READINESS_PLAN.md) and is not
merged yet. Optional outputs (PyMOL images, the interactive report) are
expected to warn and continue.

## Known caveats

- **VAMP-2 has a ceiling of k** (the number of states), and the constant
  singular function contributes 1. So 1.0 means *nothing was learned*, and a
  score above k is an estimator artefact, not a better model. Compare scores
  only at the same k, lag, dataset and estimator.
- **Choice of estimator.** The pipeline selects models on the *concatenated*
  validation score. GraphVAMPNet papers report the *per-batch* mean (batch
  1000), which is usually higher. The two are not interchangeable, see
  [`RESULTS.md`](RESULTS.md).
- **Frame time.** `--timestep` (ns) overrides the time stored in the trajectory.
  Without it the pipeline reads the time from the files. **DESRES** DCDs report
  1 ps but are written every 200 ps, so always pass `--timestep 0.2` for them,
  otherwise every lag is wrong by a factor of 200. A warning is printed when an
  inferred timestep looks implausible.
- **Independent trajectories.** The files are treated as one continuous
  trajectory by default, which is correct for chunked runs such as DESRES.
  For independent runs, pass `--no_continuous`. Without it, training pairs and
  the analysis kinetics (transition matrix, ITS, CK) treat the end of one file
  and the start of the next as consecutive frames.
- **DataLoader workers.** Training starts one DataLoader worker per CPU, using
  `SLURM_CPUS_PER_TASK` if it is set and otherwise *all* cores. On a many-core
  shared node with a low open-file limit (`ulimit -n` of 1024), this fails at
  the first batch with `received 0 items of ancdata`, and the run exits 0 (see
  above). Set `export SLURM_CPUS_PER_TASK=4` outside Slurm, or raise
  `ulimit -n`.
- **Attention-free encoders** (PaiNN) skip the attention artefacts. Everything
  else is still produced.
- **PyMOL**: the PyMOL image path in `plotting.py` is currently broken
  (`name 'pymol_executable' is not defined`, logged as "PyMOL visualization
  skipped"). The `.pml` scripts are written and can be rendered by hand.

## Tests and CI

```bash
pip install -e ".[test]"
pytest tests/ -q -m "not integration" \
    --ignore=tests/test_phase5_integration.py --ignore=tests/test_pipeline_integration.py
```

That runs the fast suite in about 2.5 minutes on CPU. The two ignored files need
real MD data on disk. `.github/workflows/ci.yml` runs the fast suite on CPU
against an installed (non-editable) wheel, across Python 3.10/3.12, torch
2.5.1/latest, matplotlib 3.7/latest and numpy 1.26/2.x. Testing conventions are
in [`tests/TESTING_GUIDE.md`](tests/TESTING_GUIDE.md).

## Documentation

- [`docs/tutorial_alanine.md`](docs/tutorial_alanine.md): an end-to-end tutorial.
- `docs/`: a minimal Sphinx site with API pages for the entry points. Build it
  with `pip install ".[docs]" && sphinx-build docs docs/_build`.
- [`RESULTS.md`](RESULTS.md): reproduction and encoder-comparison results.
- [`NEXT_STEPS.md`](NEXT_STEPS.md): open work.

## References

- M. Ghorbani, S. Prasad, J. B. Klauda, B. R. Brooks, *GraphVAMPNet, using graph
  neural networks and variational approach to Markov processes for dynamical
  modeling of biomolecules*, J. Chem. Phys. 156, 184103 (2022).
- A. Mardt, L. Pasquali, H. Wu, F. Noé, *VAMPnets for deep learning of molecular
  kinetics*, Nat. Commun. 9, 5 (2018).
- RevGraphVAMP: Huang et al. (2024), the reversible graph VAMPNet that the
  `--reversible --rev_three_phase` mode reproduces.
