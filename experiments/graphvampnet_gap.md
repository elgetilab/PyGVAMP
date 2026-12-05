# GraphVAMPNet reproduction gap: τ test and retraining arms (2026-12-02 – 12-04)

**Question.** Our 10-seed perbatch VAMP-2 sits below the GraphVAMPNet paper on all
three systems: Trp-cage 4.6516 vs 4.79 (−0.138), Villin 3.6923 vs 3.78 (−0.088),
NTL9 4.3459 vs 4.59 (−0.244). Already ruled out before this round: encoder choice,
train/val split leakage, per-batch estimator bias, VAMP-2 ceiling breaches.

**Verdict.** The gap is **not** explained by the epoch budget or by the paper's
distance-feature basis: each moves Trp-cage by ≤ 0.01. It **is** consistent with a
shorter effective lag than stated: our own models reach the paper's numbers when
scored at 0.43–0.74× the stated τ. The ratio is not the same for all three
systems, so this does not identify one specific convention. And because it is a
transfer evaluation (see caveat), it bounds the paper's effective τ rather than
proving it. We report the reproduction as *matching within a lag-convention
ambiguity*, not as an unexplained model deficit.

## 1. τ test (no retraining)

`experiments/scripts/tau_scan.py`, outputs in `experiments/runs/tau_scan/`
(unicluster job 2181806). It scores VAMP-2 on a τ ladder from each seed's saved
full-trajectory state probabilities (`analysis_fullframe/*/kinetics_probs.npz`
from the full-frame re-analysis), so no new inference is needed.

**Validity check.** At the stated τ, training's own validation split
(`random_split`, seeded, 0.3) recomputed from the saved χ reproduces the logged
scores. Concat agrees to ≤ 0.007 on every seed; perbatch to ~0.02, which is
batch-shuffle noise. The 10-seed means match the reported 4.652 / 3.692 / 4.346.

**τ\*: where our perbatch val VAMP-2 reaches the paper's value**

| System | Stated τ | τ\* median (10 seeds, range) | τ\*/τ_stated |
|---|---|---|---|
| Trp-cage | 20 ns | 11.0 ns (9.4–14.1) | 0.55 |
| Villin | 20 ns | 14.8 ns (10.8–18.6) | 0.74 |
| NTL9 | 200 ns | 86 ns (45–92) | 0.43 |

**Against the pre-registered rule** (NEXT_STEPS §3). No ratio is "implausible"
(> ×10); all three are modest shifts of ×1.35–×2.3. But they are not one
consistent factor: the "e.g. all in ×2–×4" example band holds only for NTL9.
Trp-cage and NTL9 sit near τ/2; Villin is closer to the stated τ and has the
widest seed spread. Read literally, the result is borderline, which is why the
retraining arms (§2) were run as well, by decision on 2026-12-02.

**Two side findings.**
- *Overfitting at the trained τ.* Only at the stated τ do the held-out pairs
  score below all pairs (which include training pairs): by 0.032 on Trp-cage,
  0.048 on Villin and 0.021 on NTL9 (perbatch). At every other τ the two agree.
- *t₂ is not τ-invariant over this range.* Slowest ITS, median over seeds: Trp-cage
  2.19 µs at 10 ns vs 2.72 µs at 20 ns; Villin 1.33 vs 1.39 µs (15 vs 20 ns); NTL9
  17.6 vs 20.2 µs (100 vs 200 ns). The plan expected the physics to stay fixed
  while the score moved. It does not quite: at these τ the ITS has not plateaued.
  A shorter τ would buy VAMP-2 at the cost of less converged kinetics.

**Caveat.** Transfer evaluation: models trained at the stated τ, scored at others.
It bounds the paper's effective τ; it does not prove what τ they trained at.

The October single-seed Villin pilot (`experiments/scripts/villin_tau_scan.py`,
`experiments/runs/villin_tau_scan/`, concat over all pairs) is superseded by this.

## 2. Retraining arms on Trp-cage

`cluster_scripts/unicluster/trpcage_gap_array.sh`, code 5e442ab, 3-seed screens
(seeds 0–2). Each arm changes one thing against the `trpcage_repro_v1` flags. All
seeds exited 0 and `audit.sh` passed; no seed collapsed. Per-epoch validation
scores: `experiments/runs/trpcage_gap_v1/val_scores_per_epoch.json`.

Score = perbatch at the best-concat epoch (the `aggregate_trpcage_v1_array.py` rule).

| Arm | Change | Job | Seed 0 | Seed 1 | Seed 2 | Mean | Δ vs control |
|---|---|---|---|---|---|---|---|
| control (hugin `trpcage_repro_v1`, seeds 0–2) | — | — | 4.6457 | 4.6450 | 4.6545 | 4.6484 | — |
| `rbf` | Ghorbani 2022 RBF basis: 0–3.0 nm, σ 0.2 nm | 2181826 | 4.6494 | 4.6537 | 4.6460 | 4.6497 | +0.001 |
| `ep300` | 300 epochs instead of 100 | 2181825 | 4.6612 | 4.6492 | 4.6627 | 4.6577 | +0.009 |

The pre-registered promotion threshold was +0.05 toward 4.79 (≈ 4.70); neither arm
comes close, so neither is promoted to 10 seeds. Both are reported as "no effect
larger than ~0.05".

`ep300` detail. Restricted to its own first 100 epochs, the arm scores 4.6479, the
same as control. The extra 200 epochs add +0.010, and the curves are flat. The
perbatch mean over epochs 91–100 / 191–200 / 291–300 is: seed 0
4.637 / 4.643 / 4.643; seed 1 4.644 / 4.639 / 4.630; seed 2 4.599 / 4.645 / 4.643.
Seed 1's best epoch stays at 99. Train VAMP-2 keeps rising (to 4.71–4.73) while
validation does not, consistent with the overfitting finding in §1.

Cross-machine control: the cluster's baseline seed 0 (job 2181598, earlier) gave
4.6501 against hugin's 10-seed 4.6516, so cluster and hugin numbers are comparable.
