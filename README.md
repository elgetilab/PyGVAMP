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
    is then wrong but looks complete, and the run exits 0: nothing can tell
    a wrong graph from a right one (see the tutorial, step 9).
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
    ├── kinetics_probs.npz            state probabilities of every frame (probs, segment_lengths)
    ├── transformed_traj.npz          state probabilities of the analysed (capped) frames
    ├── embeddings.npz, segment_lengths.npy, metadata.txt
    └── edge_attentions.npz, edge_indices.npz
```

- Per-frame edge attentions and indices are stored as **one compressed ragged
  container each** (`values` + `offsets` + `present`), not one `.npy` per
  frame. Read them with `pygv.utils.ragged_io.load_edge_artifacts`, which also
  reads the older per-file `edge_attentions/` directories.
- **Two inference passes.** Kinetics (transition matrix, ITS, CK, state
  diagnostics, state network) use a cheap probabilities-only pass over
  **every frame**, saved as `kinetics_probs.npz`. Cap it with
  `--kinetics_max_frames N` on very large datasets.
  Attention maps, embeddings and structures run on at most
  `analysis_max_frames` (50k) frames (`transformed_traj.npz`,
  `embeddings.npz`, edge containers).
  Both passes take frames as contiguous blocks that never cross a trajectory
  boundary (with `--no_continuous`), and estimators never pair frames across
  a block. `segment_lengths.npy` records the capped pass's blocks.
  To recompute kinetics from a saved run, use
  `pygv.utils.segments.load_probs_for_kinetics(analysis_dir)`, which prefers
  `kinetics_probs.npz` and falls back to older layouts.
- **ITS and spurious eigenvalues.** A state with very few transitions can give
  a Koopman eigenvalue ≥ 1. Such eigenvalues have no timescale. They are
  dropped with a printed warning, so process 2 is always the slowest physical
  process; the missing rows are NaN.
- The validation VAMP score used for model selection is in
  `training_complete.json` as `best_score`. That is the *concatenated*
  estimator. The training log prints the per-batch estimator next to it on
  every epoch (`Val VAMP: concat=… perbatch=…±…`).

## Did the run actually work?

**`pipeline_summary.json`** is written at the end of every run, failed or not:

```json
{
  "timestamp": "...",
  "status": "completed",
  "error": null,
  "config": { "...": "the full resolved configuration" },
  "trained_models": { "lag0.1ns_4states": "runs/.../models/best_model.pt" },
  "analysis_completed": ["lag0.1ns_4states"],
  "warnings": []
}
```

**Exit codes.** `pygvamp`, `python -m pygv` and `run_pipeline.py` exit non-zero
when a *required* result is missing:

- bad arguments (exit 2) or input validation failures (unsupported topology,
  no trajectory files, a lag that is not a whole number of frames, …);
- a model failed to train, including training aborted by the NaN guard
  (3 consecutive non-finite batches, or a non-finite validation score);
- a required analysis step failed: model loading, state assignments
  containing NaN/inf, transition matrix, ITS, CK;
- nothing was analysed (`analysis_completed` empty).

The run then stops at the first failure. `status` is `"failed"`, `error`
names the failure, and `trained_models` / `analysis_completed` still list what
finished before it. In a multi-lag sweep, a failure in one experiment stops the
remaining ones.

*Optional* outputs (PyMOL images, attention PNGs, diagnostic plots, the
interactive report, cluster structures) may fail without failing the run. Each
such failure is printed as `WARNING [source]: …`, listed in `warnings`, and
repeated in the summary printed at the end of the run. A run that exits 0 with
a non-empty `warnings` list has every required result, but not every figure.

`cluster_scripts/unicluster/audit.sh` predates this and still works. The
exit code and `status` are now the primary check.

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
  and the start of the next as consecutive frames. The dataset prints a
  warning when many files are joined this way. The default is unchanged so
  that existing campaigns stay reproducible.
- **DataLoader workers.** Training uses `SLURM_CPUS_PER_TASK` workers under
  Slurm. Outside Slurm it uses the CPUs the process may run on, capped at 8.
  If you still hit `received 0 items of ancdata` (a very low `ulimit -n`),
  set `export SLURM_CPUS_PER_TASK=2` or raise `ulimit -n`.
- **Attention-free encoders** (PaiNN) skip the attention artefacts. Everything
  else is still produced.
- **PyMOL** is found with `--pymol PATH` or as `pymol` on `PATH`. When none
  is found the images are skipped with a warning, and the `.pml` scripts are
  still written so you can render them by hand.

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
