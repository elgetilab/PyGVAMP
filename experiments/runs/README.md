# Run outputs (summary bundle)

Mirror of `/mnt/hdd/experiments/` (same directory layout), reduced to what fits
in git. Built by `experiments/scripts/build_results_bundle.sh`. Re-run it to
refresh.

**Kept verbatim:** every `*.json`, `*.csv`, `*.yaml`, `*.txt` in each run dir:
`pipeline_summary.json`, `training_complete.json`, `analysis_complete.json`,
`discovery_summary.json`, state diagnostics, ITS summaries, transition
matrices, state counts, configs, metadata, `villin_tau_scan.csv`.

**Kept as digests:**
- `<run>/logs/log_*.digest.txt`: per-run training logs.
- `logs/*.out.digest`, `logs/*.err.digest`: SLURM job logs.

A digest drops tqdm progress bars, per-batch `Batch i/n, VAMP` lines,
mid-epoch `Quick validation` lines and blank lines. It also keeps only the
first copy of the `Lag time ... corresponds to` and `Loaded N trajectories`
lines, and collapses consecutive identical lines to one line suffixed
`[repeated N times]`. Per-epoch `Train VAMP / Val VAMP` lines, best scores,
warnings (including NaN warnings), errors and tracebacks are all kept. Older
runs predate `training_complete.json`, and for those the best VAMP-2 score
lives only in the training-log digest (`Loaded best model with score: ...`).

**Full-frame re-analysis (2026-12-02):** `<exp dir>/analysis_fullframe/` holds
the text outputs of `cluster_scripts/rerun_analysis_fullframe.py` (kinetics
from every frame; see NEXT_STEPS.md item 1), including `rerun_complete.json`
with the slowest ITS per lag. Paths inside it point at the unicluster copy
(`/work/home/.../ff_rerun/`); the same directories are on hugin beside
`analysis/`. Their SLURM logs are `logs/ff_anly_*.digest`. These were added
from the cluster, not by `build_results_bundle.sh`; re-running the builder on
hugin picks them up as well.

**Not included:** model checkpoints (`*.pt`), caches (`*.pkl`), arrays (`*.npz`,
`*.npy`), plots, HTML reports, PDB/PyMOL files, and the trajectories in
`/mnt/hdd/data/`. Paths inside configs and logs still point at `/mnt/hdd`.

**GraphVAMPNet gap (2026-12-04):** `tau_scan/` holds the τ-test outputs
(`experiments/scripts/tau_scan.py`, per-seed CSV and summary per system, plus
the training-log scores it was checked against). `trpcage_gap_v1/val_scores_per_epoch.json`
holds the per-epoch validation scores of the unicluster `ep300` and `rbf` arms.
The write-up is `experiments/graphvampnet_gap.md`.
