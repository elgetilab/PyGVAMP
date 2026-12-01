# Tutorial: alanine dipeptide on a CPU

This tutorial trains a 4-state graph VAMPNet on the public alanine dipeptide
dataset. It then reads the analysis and lets the pipeline choose the number of
states itself. Everything runs on a CPU.

**How this was tested:** the commands in steps 1–7 and 9 were extracted from
this file and run as written, in order, in an empty directory on 2026-12-01.
Step 8 was run separately with the same flags. The machine was a CPU login
node with 4 threads: Python 3.12, torch 2.5.1 (CUDA build, run with `--cpu`),
torch_geometric 2.8.1, matplotlib 3.11, numpy 1.26, without PyMOL or UMAP.
Timings and numbers in the text come from that run. Expect the scores to differ
slightly on other hardware and library versions. PyGVAMP itself was installed
with `pip install --no-deps .` into a fresh venv. The dependencies came from an
existing environment with the versions listed.

## 1. Install

Follow [Install in the README](https://github.com/elgetilab/PyGVAMP/blob/main/README.md#install). Then check that it works:

```bash
pygvamp --help | head -3
```

## 2. Get the data

The data is the standard mdshare/PyEMMA alanine dipeptide set: 3 independent
trajectories of 250 ns each, written every 1 ps (750,000 frames in total), with
no water. It has 22 atoms, 10 of them heavy atoms. The download is about 130 MB.

```bash
mkdir -p data/alanine
BASE=http://ftp.imp.fu-berlin.de/pub/cmb-data
for f in alanine-dipeptide-nowater.pdb alanine-dipeptide-{0,1,2}-250ns-nowater.xtc; do
    curl -sSf -o "data/alanine/$f" "$BASE/$f"
done
ls -l data/alanine
```

(`cluster_scripts/download_alanine.sh` fetches the same files into a fixed
directory on our workstation.)

## 3. Limit the CPU use

Outside Slurm, training uses up to 8 DataLoader workers. On a shared machine
you may want fewer, and to cap the BLAS threads as well:

```bash
export SLURM_CPUS_PER_TASK=4 OMP_NUM_THREADS=4
```

## 4. Preview the run

`--dry_run` checks the inputs and prints the experiments the pipeline would
run, without running them:

```bash
pygvamp --traj_dir data/alanine --top data/alanine/alanine-dipeptide-nowater.pdb \
    --file_pattern 'alanine-dipeptide-*-250ns-nowater.xtc' \
    --protein_name alanine --output_dir runs --exp_name ala_k4 \
    --selection 'not element H' --timestep 0.001 --stride 20 --lag_times 0.1 \
    --n_states 4 --no_discover_states --max_retrains 0 --no_continuous --cpu \
    --dry_run
```

What the data flags mean:

- `--selection 'not element H'` makes each of the 10 heavy atoms a graph node.
  A Cα-only selection would give a single node for this molecule.
- `--timestep 0.001` sets 1 ps between saved frames. It is given explicitly
  rather than read from the XTC.
- `--stride 20` keeps every 20th frame: 37,500 frames, 20 ps apart.
- `--lag_times 0.1` is a lag of 100 ps, which is 5 strided frames. Each lag
  must be a whole number of strided frames; otherwise the pipeline stops with
  the nearest valid values.
- `--no_continuous` is needed because the three files are independent runs.
  Without it, time-lagged pairs would span the end of one file and the start
  of the next.
- `--n_states 4 --no_discover_states --max_retrains 0` trains exactly k = 4.

## 5. Train and analyse

The model settings are the small SchNet that our RevGraphVAMP alanine
reproduction uses (`cluster_scripts/alanine_rev_v1_array.sh`). They are trained
here with plain VAMP-2 for 10 epochs:

```bash
pygvamp --traj_dir data/alanine --top data/alanine/alanine-dipeptide-nowater.pdb \
    --file_pattern 'alanine-dipeptide-*-250ns-nowater.xtc' \
    --protein_name alanine --output_dir runs --exp_name ala_k4 --seed 0 \
    --selection 'not element H' --timestep 0.001 --stride 20 --lag_times 0.1 \
    --n_states 4 --no_discover_states --max_retrains 0 --no_continuous --cpu \
    --model schnet --encoder_variant v2 --hidden_dim 16 --output_dim 8 \
    --n_interactions 4 --n_neighbors 5 --no_use_embedding \
    --clf_num_layers 1 --clf_dropout 0 --clf_norm none \
    --lr 5e-4 --weight_decay 1e-5 --epochs 10 --batch_size 1000
```

This took **under 6 minutes** with 4 threads (338 s in the tested run):
preprocessing about 30 s, training about 3 min, and two analysis passes. Analysis runs once after
training and again in the analysis phase. The log prints one line per epoch:

```
Epoch 1/10, Train VAMP: 1.0572, Val VAMP: concat=1.0460, perbatch=1.0566±0.0069
...
Epoch 9/10, Train VAMP: 1.8185, Val VAMP: concat=1.8474, perbatch=1.8566±0.0439
```

## 6. Check that it actually worked

A non-zero exit code means a required result is missing (see
[the README](https://github.com/elgetilab/PyGVAMP/blob/main/README.md#did-the-run-actually-work)).
Exit 0 can still come with warnings about optional figures. Check the summary
and the markers:

```bash
python - <<'EOF'
import json, glob
s = json.load(open("runs/ala_k4/pipeline_summary.json"))
print("trained :", list(s["trained_models"]))
print("analysed:", s["analysis_completed"])
assert s["analysis_completed"] and set(s["trained_models"]) == set(s["analysis_completed"]), "incomplete run"
for m in glob.glob("runs/ala_k4/training/*/*/models/training_complete.json"):
    d = json.load(open(m))
    print(f"{m}: best VAMP-2 {d['best_score']:.3f} at epoch {d['best_epoch']} (ceiling k={d['n_states']})")
EOF
grep -n "failed" runs/ala_k4/logs/*.txt || echo "no failures logged"
```

Our run reached **VAMP-2 = 1.847** (concatenated validation estimator, best
epoch 8; a second seed gave 1.81). The scale runs from 1 to k = 4:

- 1.0 means nothing was learned (all frames in one state).
- 4.0 would mean four perfectly long-lived states.

For alanine at a 100 ps lag, only one process (the slow φ flip, about 1 ns)
is much slower than the lag, so a value a little below 2 is expected. **A
value that stays near 1.0** after the first epochs means training collapsed.
With a larger model and a learning rate of 1e-3 we saw this at stride 20, with
the score stuck at about 1.06. Rerun with another `--seed` or a lower `--lr`.

## 7. Read the results

All paths below are relative to `runs/ala_k4/analysis/lag0.1ns_4states/`:

| File | What it shows |
|---|---|
| `alanine_state_counts.txt` | frames and population per state |
| `alanine_transition_matrix_all_lag0.1ns.csv` / `.png` | row-stochastic transition matrix at τ |
| `implied_timescales/alanine_its_summary.txt` and the plot | ITS vs lag; flat curves mean Markovian at that lag |
| `chapman_kolmogorov/*.png` | CK test at 0.5τ, τ and 2τ |
| `alanine_state_diagnostics.json` and the eigenvalue/JSD plots | whether k is too large |
| `state_<i>/*.pdb` | 10 representative frames and the average structure per state |
| `kinetics_probs.npz` (`probs`, `segment_lengths`) | state probabilities of every frame, frames × k; the kinetics are computed from these |
| `transformed_traj.npz` (`arr_0`) | state probabilities of the frames used for attention and structures (at most 50k) |
| `../../alanine_interactive_report.html` | everything above in one browsable page |

What our run gave:

- **Populations:** 0.60 / 0.06 / 0.16 / 0.19.
- **ITS** (`implied_timescales/alanine_its_summary.txt`): the slowest process
  rises with the lag and levels off at about 1.0–1.16 ns from a lag of about
  0.2 ns onwards. That is consistent with the known ~1 ns φ flip. The other
  two processes stay below 0.1 ns, at or under the lag time, so they are not
  resolved.
- **Diagnostic** (`alanine_state_diagnostics.json`): `"effective_n_states": 3,
  "recommendation": "retrain"`, with merge group `[0, 2, 3]`. States 1, 3 and 4
  (populations 0.60, 0.16 and 0.19) are one kinetic basin at this lag: in the
  transition matrix, states 3 and 4 jump to state 1 with probability about 0.5
  within one lag. This is how the diagnostic flags that k is too large. The
  next section lets the pipeline act on it.

To work with the probabilities directly:

```bash
python - <<'EOF'
import numpy as np
p = np.load("runs/ala_k4/analysis/lag0.1ns_4states/kinetics_probs.npz")["probs"]
print(p.shape, "hard-assignment populations:", np.bincount(p.argmax(1), minlength=p.shape[1]) / len(p))
EOF
```

The per-frame edge attentions are in `edge_attentions.npz` and
`edge_indices.npz`. Read them with
`pygv.utils.ragged_io.load_edge_artifacts(<analysis dir>)`, which returns one
array per frame.

PyMOL is not installed here, so the run prints a `WARNING [pymol…]` line and
lists it under `warnings` in `pipeline_summary.json`. The `state_*` folders
contain `.pdb` and `.pml` files instead of rendered PNGs. That is expected,
and the run still exits 0.

## 8. Let the pipeline choose k

Remove the three flags that fixed k. Preparation then runs Graph2Vec state
discovery and proposes a k. After the first analysis, the diagnostic retrain
loop can lower it further:

```bash
pygvamp --traj_dir data/alanine --top data/alanine/alanine-dipeptide-nowater.pdb \
    --file_pattern 'alanine-dipeptide-*-250ns-nowater.xtc' \
    --protein_name alanine --output_dir runs --exp_name ala_discover --seed 0 \
    --selection 'not element H' --timestep 0.001 --stride 20 --lag_times 0.1 \
    --max_states 6 --max_retrains 2 --no_continuous --cpu \
    --model schnet --encoder_variant v2 --hidden_dim 16 --output_dim 8 \
    --n_interactions 4 --n_neighbors 5 --no_use_embedding \
    --clf_num_layers 1 --clf_dropout 0 --clf_norm none \
    --lr 5e-4 --weight_decay 1e-5 --epochs 10 --batch_size 1000
```

**This step is slow on a CPU.** In the tested run, preparation took 25
minutes. Most of that was Graph2Vec state discovery and its t-SNE/KMeans/GMM
sweep, which runs on all 37,500 graphs. Each (re)train-and-analyse round then
took about 6 minutes, so a full run takes 45–50 minutes. Our run hit its
40-minute time limit during the last analysis. What it did up to that point:

1. **Discovery:** for every embedding (raw Graph2Vec, 2-D and 3-D t-SNE),
   silhouette, BIC and AIC all picked k = 6 and the elbow method picked 3–4.
   The pipeline takes the maximum, so it printed `Using discovered
   n_states = 6`. The sweep is in
   `preparation/prep_*/state_discovery/` and in the `state_discovery` entry
   of `dataset_stats.json`.
2. **k = 6 model** (`training/lag0.1ns_6states`): best validation VAMP-2
   1.898, about the same as the 4-state model. The extra states add no slow
   processes.
3. **Diagnostic:** `Recommendation: RETRAIN with ~3 states (reduction from 6)`.
4. **Retrain round 1** (`training/lag0.1ns_3states_retrained`, warm start:
   the k = 6 encoder is kept and only the classifier head is replaced):
   VAMP-2 1.868 at k = 3. Its diagnostic recommended 2 states, which matches
   the single slow process seen in the ITS.
5. **Retrain round 2** (`training/lag0.1ns_2states_retrained2`): VAMP-2 1.853
   at k = 2. This is the last round `--max_retrains 2` allows. The time limit
   stopped the run during this model's analysis, so `pipeline_summary.json`
   was never written. Without the limit, the run would have finished here.

So without being told k, the pipeline moved from 6 to 3 to 2 states. That
matches the k = 4 analysis in step 7. If you only want discovery's suggestion
without the retrain loop, add `--max_retrains 0`.

## 9. Re-run only the analysis

To regenerate plots after changing analysis code, or to redo the analysis of a
finished model, repeat the **exact** command from step 5 with one change:
replace `--exp_name ala_k4` with `--resume ala_k4 --only_analysis`.

```bash
rm runs/ala_k4/analysis/lag0.1ns_4states/analysis_complete.json
pygvamp --traj_dir data/alanine --top data/alanine/alanine-dipeptide-nowater.pdb \
    --file_pattern 'alanine-dipeptide-*-250ns-nowater.xtc' \
    --protein_name alanine --output_dir runs --resume ala_k4 --only_analysis --seed 0 \
    --selection 'not element H' --timestep 0.001 --stride 20 --lag_times 0.1 \
    --n_states 4 --no_discover_states --max_retrains 0 --no_continuous --cpu \
    --model schnet --encoder_variant v2 --hidden_dim 16 --output_dim 8 \
    --n_interactions 4 --n_neighbors 5 --no_use_embedding \
    --clf_num_layers 1 --clf_dropout 0 --clf_norm none \
    --lr 5e-4 --weight_decay 1e-5 --epochs 10 --batch_size 1000
```

Why the full command:

- The analysis loads the trained network from `best_model.pt`, but it rebuilds
  the graphs from the command-line flags. It does **not** read the
  experiment's `config.yaml`. When we tried a shortened command without
  `--n_neighbors 5`, the graphs were built with the default of 4 neighbours.
  The model then produced nonsense: populations 0.24 / 0.72 / 0.00 / 0.04 and
  all non-trivial eigenvalues below 0.01. The run still exited 0 and wrote
  `analysis_complete.json`.
- `--epochs` must match: a finished model only counts when its recorded epoch
  budget is at least the requested one. With a mismatch the run prints
  `No trained models found` and exits 1.
- `--resume` is resolved relative to `--output_dir`.

## 10. Going further

- **Closer to the literature.** RevGraphVAMP (Huang 2024) reports VAMP-2
  4.41 at k = 6, using every frame (`--stride 1`) and a 1 ps lag. Our
  reproduction got 4.402 ± 0.244 over 10 seeds, with the reversible three-phase
  schedule (`--reversible --rev_three_phase`). The full command is in
  `cluster_scripts/alanine_rev_v1_array.sh` and the results are in
  `experiments/revgraphvamp_repro.md`. It needs a GPU (750k frames, 350
  epochs).
- **Several lags at once.** Use `--lag_times 0.02 0.05 0.1 0.2 --auto_stride`
  and compare the ITS across models. See
  [Run modes](https://github.com/elgetilab/PyGVAMP/blob/main/README.md#run-modes).
- **Comparing scores.** Only compare numbers at the same k, lag, stride and
  estimator. See [Known caveats](https://github.com/elgetilab/PyGVAMP/blob/main/README.md#known-caveats).
