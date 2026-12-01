# Next steps

Agreed order, 2026-12-01. Status of the campaign itself: [`RESULTS.md`](RESULTS.md).

---

## 1. ITS/CK time calibration — FIXED, validating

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

**Remaining:**
- [ ] Real-data check: Trp-cage seed 0 re-analysed with the fix (cluster job
      2181609, scratch copy in `~/pygv_scratch/calib_check/`). Before the fix the
      slowest ITS was ~90-150 ns; Trp-cage's folding relaxation is microseconds.
- [ ] Commit, then re-run analysis only (`--only_analysis`, minutes per seed) for
      any run whose ITS/CK/transition matrix will be reported: Trp-cage, Villin,
      NTL9, α3D, Aβ42 red, alanine, AT1R.
- [ ] Correct the docs that quote analysis timescales: `experiments/atr_d.md`
      (~1.5 / 0.84 / 0.30 µs), NTL9 cross-seed ITS in
      `claude/ANALYSIS_RECOVERY_AND_OPEN_ITEMS.md` (its open item #1 is this bug).

## 2. Tool readiness — run as a workflow

Plan with seven independent workstreams (fail loudly, packaging, CI matrix, test
hygiene, analysis output format, correctness debt, docs), acceptance criteria
and merge order: [`claude/TOOL_READINESS_PLAN.md`](claude/TOOL_READINESS_PLAN.md).

## 3. τ test — is the GraphVAMPNet gap a lag convention?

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
- The `tau10/tau5/tau2` retraining arms: superseded by the τ test above.
