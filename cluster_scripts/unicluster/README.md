# University cluster scripts

Scripts for the university Slurm cluster (`master01`, ssh alias `unicluster`).
How it differs from hugin, and why each script looks the way it does, is in the
header of `env.sh`. General porting background: `claude/PORTING.md`.

| file | runs on | does |
|---|---|---|
| `env.sh` | cluster (sourced) | paths, venv python, `pygvamp` wrapper, preflight, banner |
| `sync_code.sh` | workstation | ships committed `HEAD` to `~/PyGVAMP`, writes `REVISION` |
| `sync_data.sh` | workstation | streams a dataset hugin → cluster, verifies count/bytes |
| `trpcage_gap_array.sh` | cluster (sbatch) | Trp-cage validation + gap-ablation arms |
| `audit.sh` | cluster | per-seed completion/NaN/OOM check; run before aggregating |
| `sync_rerun.sh` | workstation | copies the data, models and dataset caches the full-frame re-analysis needs from hugin |
| `rerun_fullframe_array.sh` | cluster (sbatch) | full-frame re-analysis, one task per experiment dir in `cluster_scripts/rerun_fullframe_exp_dirs.txt` |

## Layout on the cluster

```
~/PyGVAMP/                 synced code (+ REVISION)
~/envs/pygvamp/            venv: Python 3.12, torch 2.5.1+cu121, PyG 2.8.1
~/pygv_data/<as on hugin's /mnt/hdd/data>/
~/pygv_experiments/<campaign>/<arm>/seed_XX/exp_*/
~/pygv_experiments/logs/   Slurm .out/.err
```

## First campaign: Trp-cage gap

```bash
# workstation
cluster_scripts/unicluster/sync_code.sh
cluster_scripts/unicluster/sync_data.sh trpcage/DESRES-Trajectory_2JOF-0-c-alpha

# cluster, from ~/PyGVAMP
GAP_ARM=baseline sbatch --array=0 cluster_scripts/unicluster/trpcage_gap_array.sh
#   -> read the wall time, then the remaining baseline seeds and the 3-seed arm screens
GAP_ARM=baseline sbatch --array=1-9%4 cluster_scripts/unicluster/trpcage_gap_array.sh
for a in tau10 tau5 tau2 ep300 rbf; do
    GAP_ARM=$a sbatch --array=0-2%2 cluster_scripts/unicluster/trpcage_gap_array.sh
done

# after each arm
cluster_scripts/unicluster/audit.sh ~/pygv_experiments/trpcage_gap_v1/<arm>
~/envs/pygvamp/bin/python cluster_scripts/aggregate_trpcage_v1_array.py \
    --root ~/pygv_experiments/trpcage_gap_v1/<arm>
```

The decision rule (validation threshold, 0.05 promotion threshold) is in the
header of `trpcage_gap_array.sh`. Note that the aggregator reads only the
*latest* training log per seed, so a seed that was resumed mid-training shows
only the post-resume epochs. Check those seeds by hand.

## Known cluster quirks

- 3 tests are precision-flaky on the compute nodes (gradient-flow tests use a
  constant loss; VAMP1 ceiling test has a float32 1e-4 tolerance). They pass on
  the login node. Not a porting problem.
- `scancel -u $USER` cancels everything on the account; cancel by job ID.
