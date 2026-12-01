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

**State on `tool/integration` (2026-12-01):** W5 (merge 98d29c1) and W2+W3
(merge c837f80) are merged. W7 (docs) is on `tool/w7-docs`, which is based on
that integration head. Open items:

- [ ] **Not merged into `tool/integration`:** W1 (fail loudly, branch
      `tool/w1-fail-loudly`) and W4+W6 (test hygiene and correctness debt,
      branch `tool/w4w6-tests-and-debt`). The README's exit-code section
      describes the current behaviour: a failed training or analysis still exits 0.
      Rewrite that section once W1 lands. The PyMOL `pymol_executable` caveat
      can be dropped once W6 lands.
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
- [ ] **DataLoader worker count is not configurable.** Training uses
      `SLURM_CPUS_PER_TASK`, or all cores when it is unset, with
      `persistent_workers` and `prefetch_factor=4`. On the 56-core cluster
      login node (`ulimit -n` 1024), the alanine tutorial failed at the first
      batch with `received 0 items of ancdata`, and the run exited 0 with
      `trained_models: {}`. The README and tutorial document
      `export SLURM_CPUS_PER_TASK=4` as a workaround. Fix: add a
      `--num_workers` flag (default `min(available_cpus(), 8)`) and include
      the failure in W1's must-fail set.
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
      and exits 0. Either ignore the epoch budget when `--only_analysis` is set,
      or fail loudly.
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
