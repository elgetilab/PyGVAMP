# Next steps

Agreed order, 2026-12-01. Status of the campaign itself: [`RESULTS.md`](RESULTS.md).

---

## 1. ITS/CK time calibration — FIXED, validated, all reported runs re-analysed

**The bug.** Analysis capped inference at `analysis_max_frames` (50k) by drawing
frames uniformly at random, then treated neighbouring rows as one frame apart.
Every transition matrix, implied timescale and CK test from a dataset larger
than 50k frames was miscalibrated, by about `n_frames / 50k`:
~21x on Trp-cage (1.04M frames), ~295x on NTL9 (14.7M). The merged
interactive report additionally computed its transition matrix on a
stratified random 5000-frame sample, so it was wrong even for small systems.
Separately, nothing ever passed `--no_continuous`, so for multi-trajectory
datasets (Aβ42: 5119 runs, AT1R: 40, alanine: 3) kinetics, and to a small
extent training pairs, crossed trajectory seams.

**Not affected:** every VAMP-2 number in `RESULTS.md` (computed by the training
estimator, not the analysis path), populations, and the GTT t₂ values (derived
from validation VAMP-2, deliberately not from the ITS output).

**The fix** (`pygv/utils/segments.py`): contiguous-block subsampling that never
crosses a trajectory boundary, `segment_lengths` threaded through the transition
matrix / ITS / CK / report / `for_publication/paper_analysis.py`, and
`segment_lengths.npy` saved beside `transformed_traj.npz` so anything that
reloads probabilities can recompute kinetics correctly. Tests:
`tests/test_kinetics_calibration.py` (two-state Markov chain with an exactly
known timescale; demonstrates the old error and pins the fix).

**Second step: full-frame kinetics plus an eigenvalue guard** (merged to `main`
in 7398a6a). The block fix got the time axis right, but kinetics from 32 blocks
of 1600 frames were noisy for rare states. On Trp-cage seed 0 (cluster job
2181609), a state with 1.2% of frames appeared in a single block. That gave
Koopman eigenvalues of 1.002–1.048. `get_its` took the largest eigenvalue as
the stationary one, so the real stationary eigenvalue (1) was reported as
process 2, with t₂ of ±1e7–1e9 ns at most lags.
- Kinetics now use a probabilities-only pass over **every** frame, saved as
  `kinetics_probs.npz`; `--kinetics_max_frames` caps it.
- The stationary eigenvalue is the one closest to 1, and eigenvalues ≥ 1 are
  dropped with a warning.
- ITS/CK lag grids are built in whole frames.
- Tests: `tests/test_full_frame_kinetics.py`.

**Real-data check — done** (Trp-cage seed 0, cluster job 2181620, scratch copy in
`~/pygv_scratch/calib_check/`; full-frame pass over 1,044,000 frames took 77 s):

| lag (ns)                     | 0.2 | 11   | 22   | 33   | 45   | 56   | 67   | 78   | 89   | 100  |
|------------------------------|-----|------|------|------|------|------|------|------|------|------|
| t₂, original random subsample (ns) | 103 | 150 | 137 | 129 | 119 | 114 | 107 | 100 | 93 | 88 |
| t₂, 32 contiguous blocks (ns) | 1e2 | 1e7 | 1e9 | −3e9 | 1e8 | 5e8 | −1e9 | 9e8 | 6e8 | −3e9 |
| **t₂, full frame (ns)**      | 201 | 2515 | 2816 | 2895 | 2973 | 3027 | 3061 | 3083 | 3084 | 3086 |
| t₃, full frame (ns)          | 49  | 526  | 583  | 575  | 563  | 554  | 547  | 540  | 530  | 524  |

The slowest process levels off at about 3.0–3.1 µs from 45 ns lag onwards.
This compares with the ~2.5 µs folding relaxation from Lindorff-Larsen 2011
(folding ~14 µs, unfolding ~3 µs). Before the fix it was ~0.1 µs, about 30× too
short.

**Remaining:**
- [x] Real-data check (above).
- [x] Re-run the analysis of every reported run — **done 2026-12-02**: 100
      analyses in 91 experiment dirs (all of Trp-cage v1, Villin v11, NTL9 v2,
      α3D SchNet + PaiNN, Aβ42 red std/rev_v1/rev_v2, alanine rev_v1, AT1R std,
      including retrained models), all exit 0. hugin's GPUs were busy, so it
      ran on unicluster (job 2181689 + test 2181686) from copies made by
      `cluster_scripts/unicluster/sync_rerun.sh`.
      `cluster_scripts/rerun_analysis_fullframe.py` takes every setting from
      each run's `config.yaml` (not `--only_analysis`, see section 2's open
      items) and writes `<exp dir>/analysis_fullframe/<analysis>/`, copied back
      to hugin beside the untouched `analysis/`; text outputs and log digests
      are in `experiments/runs/`.
- [x] Correct the docs that quote analysis timescales:
      `claude/ANALYSIS_RECOVERY_AND_OPEN_ITEMS.md` (NTL9 t₂ 316 ns → 21.5 µs)
      and `experiments/atr_d.md` (values unchanged, caveat withdrawn: AT1R's
      20k frames were under the 50k cap, so the old analysis used every frame).

**Full-frame results** (slowest ITS t₂ at the largest lag; median over seeds,
range in brackets; "old" = median of the old analyses' max t₂):

| campaign | analyses | frames | t₂ full frame | old t₂ |
|---|---|---|---|---|
| Trp-cage v1 | 10 | 1.04M | 3.17 µs (3.07–3.27) | 0.15 µs |
| Villin v11 | 10 | 0.63M | 1.28 µs (1.20–1.54) | 0.10 µs |
| NTL9 v2 | 10 | 14.76M | 21.5 µs (21.1–22.0) | 0.44 µs |
| α3D SchNet / PaiNN | 10 / 10 | 0.35M | 13.2 / 13.4 µs | 2.2 / 2.3 µs |
| Aβ42 red std (+ retrained) | 7 + 8 | 1.26M | 135 / 158 ns | 9 ns |
| Aβ42 red rev_v1 / rev_v2 | 10 / 10 | 1.26M | 135 / 136 ns | 8 ns |
| alanine rev_v1 | 10 | 0.75M | 0.60 ns | – |
| AT1R std (+ retrained) | 4 + 1 | 0.02M | 2.0 / 4.6 µs | 2.1 / 6.3 µs |

t₂ levels off with lag (last lag within ~5% of the mid-range lag) except
α3D (+16%) and alanine (+38%; its grid stops at 5 ps, so 0.6 ns is a lower
bound). The eigenvalue guard fired only for Villin seed 0 (4 lags).

## 2. Tool readiness — run as a workflow

Plan with seven independent workstreams (fail loudly, packaging, CI matrix, test
hygiene, analysis output format, correctness debt, docs), acceptance criteria
and merge order: [`claude/TOOL_READINESS_PLAN.md`](claude/TOOL_READINESS_PLAN.md).

**State on `tool/integration` (2026-12-01):** all tracks merged: W5, W2+W3, then
W4+W6 and W1. Their verifiers had failed them; both blockers were fixed before
the merge.
- W1: ITS failures were still swallowed inside `analyze_implied_timescales`.
- W4+W6: the library started `os.cpu_count()` DataLoader workers outside Slurm.

Also on `tool/integration`: full-frame kinetics plus the Koopman eigenvalue
guard (see item 1). `tool/w7-docs` is merged up to date with these. Fast
suite: 868 passed, 0 failed, at OMP 1 and 4, on the cluster login node.

Open items:

- [ ] **W3 acceptance needs `main`:** the green CI badge on `main` and the
      check that a reintroduced `cm.get_cmap` fails a matrix cell can only be
      done after the merge to `main`.
- [ ] **Speed claim: measure it or leave it out.** The old README claimed "up to
      50x" over the original GraphVAMPNet with no measurement behind it. W7
      replaced the claim with a statement that it is unmeasured. To measure it,
      run the original GraphVAMPNet (ghorbanimahdi73/GraphVampNet) and PyGVAMP
      on the same system and hardware (one GPU, e.g. Trp-cage at the paper
      configuration), with matching graph size, batch size and k. Report
      median epoch wall time over ≥5 epochs after warm-up, plus preprocessing
      time separately. Put the number and the exact commands in the README only
      if it holds up.
- [x] **DataLoader worker count.** Outside Slurm, workers are now limited to
      the CPU affinity, capped at 8. A training failure exits non-zero (W1).
      A `--num_workers` flag would still be nice to have.
- [ ] **`--only_analysis` rebuilds graphs from the CLI, not from the run's
      `config.yaml`.** In the alanine tutorial, a re-analysis without the
      training's `--n_neighbors 5` built graphs with 4 neighbours. The trained
      model then gave populations 0.24/0.72/0.00/0.04 and eigenvalues below
      0.01, instead of 0.60/0.06/0.16/0.19 with diagnostic λ₂ ≈ 0.48. It exited 0 and wrote
      `analysis_complete.json`. Fix: on `--resume`, load the data, graph and
      model settings from `config.yaml` and refuse conflicting CLI values. The
      README and tutorial currently say to repeat the full command.
- [ ] **`--only_analysis` on a resumed run silently finds no model** unless
      `--epochs` matches the trained budget. The completion marker requires
      `epochs_requested ≥` the current request, and the request defaults to
      the preset's epoch count. The run then prints "No trained models found"
      and exits 1 (W1). Better: ignore the epoch budget when `--only_analysis`
      is set.
- [ ] **Retrain-loop analyses write no `analysis_complete.json`.**
      `_run_retrain_loop` does not call `_write_analysis_marker`, so on resume
      every `*_retrained*` analysis runs again. This was seen in the tutorial's
      discovery run.
- [ ] **State discovery is slow on a CPU.** Graph2Vec plus the t-SNE/KMeans/GMM
      sweep on 37,500 alanine graphs took 25 min with 4 threads, compared with
      about 3 min for the training itself. Graph2Vec always trains on every
      frame. The sweep subsamples only above `clustering_max_samples`, which is
      100k by default and not a CLI flag. Measure which part dominates, then
      expose a smaller cap.
- [ ] **Attention plots with several atoms per residue.**
      `plot_state_edge_attention_maps` raised on these, which aborted the whole
      analysis. It was fixed on `tool/w7-docs`
      (`tests/test_attention_map_labels.py`). The interactive report's 3D
      attention view still warns "PDB has 3 residues but attention values have
      10 dimensions" for the alanine heavy-atom selection. Aggregate atom
      attention to residues there, as `plot_state_attention_weights` already
      does.

## 3. τ test — is the GraphVAMPNet gap a lag convention? — DONE (2026-12-04)

**Outcome** (full write-up: `experiments/graphvampnet_gap.md`; summary in
`RESULTS.md`):
- [x] τ scan, 10 seeds × 3 systems from the saved full-frame χ (job 2181806,
      `experiments/scripts/tau_scan.py`, outputs `experiments/runs/tau_scan/`).
      It reproduces the logged val scores at the stated τ. τ\*/τ_stated = 0.55 /
      0.74 / 0.43 (Trp-cage / Villin / NTL9): not implausible, but not one
      consistent factor, so the rule below comes out borderline.
- [x] Retraining arms run anyway (decision 2026-12-02), Trp-cage seeds 0–2:
      `rbf` +0.001 (job 2181826), `ep300` +0.009 (job 2181825), both far below
      the +0.05 promotion threshold. Not promoted.
- Verdict: the gap is not epochs or the edge basis. It is consistent with a
  shorter effective τ, bounded rather than proven. Blocker closed as "reproduced
  within a lag-convention ambiguity".

The original plan follows, kept for the record.

**Question.** Our Trp-cage / Villin / NTL9 VAMP-2 undershoot the paper by
0.14 / 0.09 / 0.24. VAMP-2 rises mechanically as τ shrinks (Villin v9: 3.71 →
3.90 from τ alone). If the paper's effective τ was shorter than its stated 20 /
20 / 200 ns, the gap is a reporting convention, not a model deficit.

**Method — no retraining.** Generalise `experiments/scripts/villin_tau_scan.py`
(currently hardcoded to two Villin models and `/mnt/hdd` paths) into
`experiments/scripts/tau_scan.py <system> <run dirs...>`:
1. Load each trained model; run inference on the **full** trajectory in time
   order (not `transformed_traj.npz`; full inference also sidesteps item 1).
2. Score VAMP-2 at a τ ladder (e.g. 1, 2, 5, 10, 15, 20, 30, 50 ns; NTL9 up to
   200 ns) with **both** estimators: concat and perbatch (batch 1000, the
   paper's). Compare against the paper with perbatch only.
3. Per seed: τ* where VAMP-2(τ) crosses the paper value; t₂(τ) from the same χ
   to confirm the physics is unchanged while the score moves.

**Inputs.** The existing 10-seed models: Trp-cage `trpcage_repro_v1`, Villin
`villin_repro_v11`, NTL9 `ntl9_repro_v2` (all on hugin `/mnt/hdd/experiments`),
plus the cluster's Trp-cage seed 0 as a cross-machine point. Run on hugin, where
models and data already are. Cost is inference only; NTL9 (14.7M frames) is
the long one, roughly an hour of GPU per seed, so start with 3 seeds there.

**Decision rule (write the outcome into `RESULTS.md`):**
- τ*/τ_stated is consistent across the three systems (e.g. all in ×2–×4):
  the gap is a lag convention. Report it as such, with the τ* table, and close
  the blocker. GraphVAMPNet reproduction counts as done.
- Inconsistent or τ* implausible (> ×10): τ is not the explanation. Only then
  run the parked single-variable arms on the cluster
  (`cluster_scripts/unicluster/trpcage_gap_array.sh`: `ep300`, `rbf`, one or two
  seeds each; hugin's 10 seeds serve as control, cluster seed 0 matched them at
  4.6501 vs 4.6516).

Caveat to state with any result: this is a *transfer* evaluation (models trained
at the stated τ, scored at others). It bounds the paper's effective τ; it does
not prove what they trained at.

## 4. After that — the paper

- **Kinetics validation table:** t₂ (calibrated, after item 1) vs the published
  folding/relaxation times for the DESRES fast folders already on disk (12 systems,
  Lindorff-Larsen 2011). Replaces "VAMP-2 within x of a paper" with a physical check.
- **Main argument:** fixed-τ VAMP-2 is saturated (α3D at 98.8% of ceiling) and
  convention-dependent (item 3); report τ-invariant quantities (ITS plateaus).
  The encoder null (Category 2) is evidence for this, not a failed contribution.
- **Application:** Aβ42 oxidised vs reduced (data in hand; the reduced model is
  validated by the RevGraphVAMP reproduction).
- **Candidate for a non-saturating encoder test:** AT1R (319 Cα), with the
  collaborator data.

## Parked

- Baseline seeds 1–9 on the cluster: not needed (seed 0 reproduced hugin).
- `ep300` / `rbf` at 10 seeds: not promoted (3-seed screens moved +0.009 / +0.001,
  threshold +0.05). See `experiments/graphvampnet_gap.md`.
- The `tau10/tau5/tau2` retraining arms: superseded by the τ test above.
