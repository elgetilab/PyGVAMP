# Kinetics validation: t₂ vs published folding kinetics (DESRES fast folders)

NEXT_STEPS §4, first item. It replaces "VAMP-2 within x of a paper" with a physical
check: does the slowest implied timescale t₂ of our models match the folding
kinetics measured on the same trajectories?

Status 2026-12-05: desk part done. Literature values for all 12 systems are below,
and 5 systems are compared. Data for all 12 is on hugin (§3); 7 need training runs.

## 1. Literature values

**Source: Lindorff-Larsen et al. 2011, Science 334:517, Supporting Online Material,
Table S1** (revision of 11 Dec 2015, which corrected only T_m). A copy is on hugin
at `/mnt/hdd/data/DESHAW/lindorff-larsen_som-revision1.pdf`. τ_f and τ_u are mean
folding and unfolding times, with the standard errors as printed, and N_f/N_u are
the folding/unfolding events observed. Folding states were assigned with a
dual-cutoff (RMSD-based) definition, counting only full transitions (SOM §1).

Derived here: **τ_relax = τ_f·τ_u/(τ_f+τ_u) = 1/(k_f+k_u)**, the two-state
relaxation time, which is what a slowest ITS estimates. Its error assumes τ_f and
τ_u are independent.

Cross-checks: Dickson & Brooks, JACS 135:4729 (2013), Table 1
(https://pmc.ncbi.nlm.nih.gov/articles/PMC3619186/) quotes τ_u and P_u from this
table, and every system agrees. arXiv 2507.07390 Table 7 gives chignolin 0.6 and
Trp-cage 14 µs (agree) but BBA 2.8 µs, against S1's 18(5); that row of theirs is
wrong.

| Protein | PDB | Res | Sims | Time (µs) | N_f / N_u | T (K) | τ_f (µs) | τ_u (µs) | **τ_relax (µs)** |
|---|---|---|---|---|---|---|---|---|---|
| Chignolin (CLN025) | 1UAO | 10 | 1 | 106 | 39 / 38 | 340 | 0.6(1) | 2.2(4) | 0.47 ± 0.06 |
| Trp-cage | 2JOF | 20 | 1 | 208 | 12 / 12 | 290 | 14(4) | 3(1) | 2.47 ± 0.69 |
| BBA | 1FME | 28 | 2 | 325 | 14 / 14 | 325 | 18(5) | 5(1) | 3.91 ± 0.66 |
| Villin | 2F4K | 35 | 1 | 125 | 34 / 34 | 360 | 2.8(5) | 0.9(2) | 0.68 ± 0.12 |
| WW domain (FiP35 GTT) | 2F21 | 35 | 2 | 1137 | 12 / 11 | 360 | 21(6) | 80(24) | 16.6 ± 3.9 |
| NTL9 | 2HBA | 39 | 4 | 2936 | 17 / 14 | 355 | 29(7) | 175(47) | 24.9 ± 5.2 |
| BBL | 2WXC | 47 | 2 | 429 | 12 / 11 | 298 | 29(8) | 7(2) | 5.64 ± 1.3 |
| Protein B (PRB) | 1PRB | 47 | 1 | 104 | 19 / 19 | 340 | 3.9(9) | 1.6(4) | 1.13 ± 0.22 |
| Homeodomain (UVF) | 2P6J | 52 | 2 | 327 | 27 / 28 | 360 | 3.1(6) | 9(1) | 2.31 ± 0.34 |
| Protein G (NuG2) | 1MI0 | 56 | 4 | 1155 | 12 / 13 | 350 | 56(16) | 37(10) | 22.3 ± 4.4 |
| α3D | 2A3D | 73 | 2 | 707 | 12 / 12 | 370 | 27(8) | 31(9) | 14.4 ± 3.0 |
| λ-repressor | 1LMB | 80 | 4 | 643 | 10 / 12 | 350 | 49(15) | 13(4) | 10.3 ± 2.6 |

## 2. Comparison for the systems we have

t₂ = slowest ITS from the full-frame re-analysis (NEXT_STEPS §1), median over 10
seeds at the largest analysis lag, with the seed range. The WW row is a single
seed from the GTT lag sweep (`experiments/gtt_lagsweep.md`): its k=2 t₂ is derived
from the validation VAMP-2, so the old 50k-subsample bug does not affect it.

| Protein | Our run | t₂ (µs) | Spread | τ_relax (µs) | **t₂ / τ_relax** | Plateau? |
|---|---|---|---|---|---|---|
| Trp-cage | `trpcage_repro_v1` | 3.17 | seeds 3.07–3.27 | 2.47 ± 0.69 | 1.28 ± 0.36 | yes (3.0–3.1 from 45 ns) |
| Villin | `villin_repro_v11` | 1.28 | seeds 1.20–1.54 | 0.68 ± 0.12 | **1.88 ± 0.33** | yes (1.35 at 56 ns, 1.28 at 100 ns) |
| WW (FiP35 GTT) | `gtt_lagsweep_v1` | 12.7 | 1 seed; 12.6–12.9 across τ 20–50 ns | 16.6 ± 3.9 | 0.76 ± 0.18 | yes |
| NTL9 | `ntl9_repro_v2` | 21.5 | seeds 21.1–22.0 | 24.9 ± 5.2 | 0.86 ± 0.18 | yes (21.2 at 556 ns) |
| α3D | `a3d_encoder_v1` SchNet / PaiNN | 13.2 / 13.4 | seeds 11.5–13.8 / 12.4–14.5 | 14.4 ± 3.0 | 0.91 ± 0.19 / 0.93 ± 0.19 | **no**, +16% from 140 to 250 ns |

The ratio errors are the literature errors only; our seed spread is much smaller.

**Reading.**
- **Four of five are consistent with 1** within the literature error: Trp-cage
  0.8σ, WW 1.3σ, NTL9 0.8σ, α3D 0.5σ (and still rising). That the slowest process
  *is* folding in these four is assumed from the agreement, not yet checked; see
  the lesson in §2a.
- **Below 1 is expected:** a variational (VAMP) estimate of the slowest timescale
  is a lower bound for an imperfect basis, up to statistical error. WW, NTL9 and
  α3D sit below as expected.
- **Villin is the outlier:** 1.88 ± 0.33, ~2.7σ above 1. **Explained (§2a):** its
  slowest process is not folding.

### 2a. Villin: which learned process is folding? (2026-12-05)

`experiments/scripts/villin_t2_check.py`, results in
`experiments/runs/villin_t2_check/villin_t2_check.json`. It computes the Cα RMSD of
all 627,907 frames to the native structure (PDB 2F4K; the two norleucines are
HETATM records there, matched by residue number). The distribution is clearly
two-state: a native peak at ~0.13 nm, a broad unfolded peak at ~0.73 nm, and a
minimum near 0.38 nm. With folded core ≤ 0.3 nm and unfolded core ≥ 0.5 nm,
22.5% of frames are folded, against the literature's 1 − P_u ≈ 0.24. For each
seed, it computes the eigenfunctions ψ_i = χ·v_i of the same Koopman estimate as
the reported ITS, and correlates each with RMSD and with the folded indicator.

**Result: identical in all 10 seeds.**

| Process (lag 100 ns) | ITS, median (range) | corr. with folded indicator |
|---|---|---|
| Slowest (t₂, the reported value) | 1.28 µs (1.20–1.54) | 0.15–0.21 (absolute r) |
| **Folding** | **0.448 µs (0.444–0.454)** | **0.91–0.92** |
| Next | 0.20–0.34 µs | ≤ 0.06 |

- **The slowest process is not folding.** It is an exchange inside the unfolded
  ensemble. Every seed learns the same four states: folded (pop. ~21%, mean RMSD
  0.24 nm, 86% in the folded core), two unfolded states (~73% and ~5%, both
  ~0.71 nm), and a rare one (~0.3%). The ~5% unfolded state exchanges with the main
  unfolded state on ~1.3 µs. The RMSD-defined fold/unfold waiting times, and so the
  literature τ, cannot see this. It is unexplained which unfolded substructure this
  is (a trap or misregistered helices?); the state structures in each seed's
  `analysis_fullframe/` can show it.
- **The folding process gives 0.448 µs against τ_relax 0.68 ± 0.12, a ratio of
  0.66 ± 0.12.** That is below 1, as the variational bound expects, but by more
  than for the other systems (~2.9σ). It is still rising with lag (0.40 µs at
  20 ns, 0.45 µs at 100 ns), and a 4-state model gives a coarse folding
  coordinate.
- **Lesson for the table: compare the folding process, not blindly t₂.** For the
  other systems the slowest process was assumed to be folding because the numbers
  matched. That has to be checked the same way (Trp-cage, NTL9, α3D, WW; cheap,
  no training), and is part of the protocol for the remaining seven.
- **Caveat on my RMSD-only kinetics.** A plain dual-cutoff assignment at 0.3 / 0.5 nm
  counts 548 folding events and gives τ_relax = 0.04 µs, far faster than the
  literature (34 events, 0.68 µs). The literature evidently used a stricter
  transition definition, so the folded fraction is the only quantity checked
  against it here. The folding *process* identification does not depend on the
  cutoffs.

## 3. Data for the remaining 7 (hugin, 2026-12-05)

All archives are in `/mnt/hdd/data/DESHAW/`, as `*-c-alpha.tar.xz` (Cα only) and
`*-protein.tar.xz` (all protein atoms).

| Protein | Archive id | Simulations in S1 | On disk | Extracted? |
|---|---|---|---|---|
| Chignolin | CLN025-0 | 1 | c-alpha + protein | no |
| BBA | 1FME-0, 1FME-1 | 2 | both, c-alpha + protein | no |
| BBL | 2WAV-0, 2WAV-1 | 2 | both, c-alpha + protein | no |
| Protein B | PRB-0 | 1 | c-alpha only | no |
| Homeodomain | UVF-1 | 2 | **UVF-1 protein only; UVF-0 missing** | no |
| Protein G | NuG2-0 … NuG2-3 | 4 | all, c-alpha + protein | NuG2-0 only (`painn_candidates/`) |
| λ-repressor | lambda-0 … lambda-3 | 4 | all, c-alpha + protein | lambda-0 only (`painn_candidates/`) |

Homeodomain: only one of its two simulations is on disk, and only as the
all-atom archive (Cα selection from it works). The literature values come from
both simulations, so this comparison would be on half the data.

Training cost reference: Trp-cage (20 Cα, 1M frames) ~10 h/seed on a 4090; the
5.6M-frame GTT sweep and NTL9 (14.7M frames) were much longer. Suggested protocol:
- the reproduction settings (SchNet), with k from the discovery loop or 2–5;
- τ ≈ τ_relax/50 to τ_relax/20;
- 3 seeds, full-frame analysis;
- t₂ read at the plateau.

Topology comes from the reduced `.mae` inside each archive
(`cluster_scripts/mae_to_topol_pdb.py`; never `system.mae`), and `--timestep` must be
set explicitly from each archive's README (200 ps → 0.2 for every system so far;
the DCD metadata says 1 ps). It is not yet checked for these seven.
