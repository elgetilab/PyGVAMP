#!/bin/bash
# ===========================================================================
# PyGVAMP on the university cluster: Trp-cage validation + GraphVAMPNet gap ablation
# ===========================================================================
# Two jobs in one script, selected by GAP_ARM:
#
#   baseline  CROSS-MACHINE VALIDATION. Exactly the trpcage_repro_v1 flags
#             (hugin: 4.6516 +/- 0.0175 perbatch, 10 seeds). Run this FIRST.
#             If the cluster's 10-seed mean does not land inside hugin's
#             scatter, cluster numbers are not comparable to hugin numbers and
#             the ablation below is meaningless until that is understood
#             (different torch 2.5.1 vs hugin's build, 4090 vs 5090, etc).
#
#   The remaining arms each change ONE thing vs baseline. They test the three
#   open explanations for the systematic GraphVAMPNet undershoot (RESULTS.md,
#   "Open blocker"):
#
#   tau10 / tau5 / tau2   tau-normalisation. VAMP-2 rises mechanically as tau
#             shrinks (Villin v9: 3.71 -> 3.90 from tau alone). Question: at
#             what tau does Trp-cage reach the paper's 4.79, and is that a
#             plausible lag-unit error (Villin suggested x2-x4)? Check t2 from
#             the ITS stays put across arms - if the physics is identical and
#             only the score moves, the gap is a reporting convention.
#   ep300     epoch budget. 300 instead of 100 epochs. If the score is still
#             climbing at epoch 100 in the baseline logs, this closes it.
#             (No LR-schedule arm: the CLI exposes no scheduler flag.)
#   rbf       edge-feature basis. Ghorbani 2022's hardcoded RBF: centres on
#             0-3.0 nm, sigma = 0.2 nm, vs our data-derived range and
#             sigma = range/K. Tested on Villin v6/v7 only single-seed and
#             BEFORE attention was fixed (v10), so never tested on the current
#             architecture.
#
# DECISION RULE (pre-registered, write the outcome into RESULTS.md):
#   - baseline: 10 seeds. Comparable if the mean is within ~0.02 of 4.6516.
#   - each other arm: 3-seed SCREEN (seeds 0-2). An arm whose mean moves
#     >= 0.05 toward 4.79 is promoted to 10 seeds. Arms moving < 0.05 are
#     reported as "no effect larger than ~0.05", not run further.
#   - tau arms will move by construction; their result is the tau that
#     matches 4.79 plus the t2 check, not a "fix".
#
# DATA: $PYGV_DATA/trpcage/DESRES-Trajectory_2JOF-0-c-alpha/ (copied from
#   hugin by sync_data.sh). 1.04M frames at stride 1, 200 ps/frame.
#   --timestep 0.2 MANDATORY (DESRES metadata reports 1 ps; 200x error).
#
# COST: hugin needed ~7-10 h/seed on a shard (2 CPUs). A whole 4090 + 8 CPUs
#   should be faster but is UNMEASURED: run baseline seed 0 alone first and
#   read the wall time before submitting the rest.
#
# SUBMIT (from $HOME/PyGVAMP on master01):
#   GAP_ARM=baseline sbatch --array=0     cluster_scripts/unicluster/trpcage_gap_array.sh
#   ...read wall time, then:
#   GAP_ARM=baseline sbatch --array=1-9%4 cluster_scripts/unicluster/trpcage_gap_array.sh
#   GAP_ARM=tau5     sbatch --array=0-2   cluster_scripts/unicluster/trpcage_gap_array.sh
#   (etc. for tau10, tau2, ep300, rbf)
#
# RESUME: re-submit the same arm/array. --exp_name makes the run directory
#   deterministic and --resume_training continues from resume_state.pt;
#   finished seeds are skipped by their completion markers.
#
# AFTER: cluster_scripts/unicluster/audit.sh <arm dir>   (exit 0 != results)
#        python cluster_scripts/aggregate_trpcage_v1_array.py --root <arm dir>
# ===========================================================================
#SBATCH --job-name=trp_gap
#SBATCH --partition=4090
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# Slurm cannot expand $HOME here and does not create the directory: sync_code.sh
# creates it. If the account/home ever changes, edit these two lines.
#SBATCH --output=/work/home/mfischer/pygv_experiments/logs/trp_gap_%A_%a.out
#SBATCH --error=/work/home/mfischer/pygv_experiments/logs/trp_gap_%A_%a.err

source "${HOME}/PyGVAMP/cluster_scripts/unicluster/env.sh"

ARM="${GAP_ARM:-}"
if [ -z "${SLURM_ARRAY_TASK_ID}" ] || [ -z "${ARM}" ]; then
    echo "ERROR: submit as e.g.  GAP_ARM=baseline sbatch --array=0 $0"
    exit 1
fi

# ---- The ONLY per-arm difference ------------------------------------------
LAG=20.0
EPOCHS=100
ARM_FLAGS=""
case "${ARM}" in
    baseline) ;;
    tau10)    LAG=10.0 ;;
    tau5)     LAG=5.0 ;;
    tau2)     LAG=2.0 ;;
    ep300)    EPOCHS=300 ;;
    rbf)      ARM_FLAGS="--distance_min 0.0 --distance_max 3.0 --gaussian_var 0.2" ;;
    *) echo "ERROR: unknown GAP_ARM='${ARM}' (baseline|tau10|tau5|tau2|ep300|rbf)"; exit 1 ;;
esac

pygv_preflight --exp_name --resume_training --gaussian_var || exit 1

DATA="${PYGV_DATA}/trpcage/DESRES-Trajectory_2JOF-0-c-alpha"
N_DCD=$(ls "${DATA}"/2JOF-0-c-alpha/2JOF-0-c-alpha-*.dcd 2>/dev/null | wc -l)
if [ "${N_DCD}" -eq 0 ] || [ ! -f "${DATA}/topol.pdb" ]; then
    echo "ERROR: Trp-cage data missing under ${DATA} (dcd files: ${N_DCD}). Run sync_data.sh."
    exit 1
fi

SEED=${SLURM_ARRAY_TASK_ID}
ARM_DIR="${PYGV_EXP}/trpcage_gap_v1/${ARM}"
RUN_DIR=$(printf "%s/seed_%02d" "${ARM_DIR}" "${SEED}")
EXP_NAME=$(printf "exp_trpcage_%s_s%02d" "${ARM}" "${SEED}")
mkdir -p "${RUN_DIR}"
scontrol update JobId="${SLURM_JOB_ID}" Name="trp_${ARM}_s${SEED}" 2>/dev/null

echo "============================================================"
echo "Trp-cage gap ablation: arm=${ARM}  seed=${SEED}"
echo "============================================================"
echo "Out:      ${RUN_DIR}/${EXP_NAME}"
echo "Varies:   lag=${LAG} ns  epochs=${EPOCHS}  extra='${ARM_FLAGS}'"
echo "Data:     ${DATA}  (${N_DCD} dcd)"
pygv_banner
echo "============================================================"

cd /tmp   # never import pygv from a CWD that shadows the install
pygvamp \
    --traj_dir "${DATA}/2JOF-0-c-alpha/" \
    --top      "${DATA}/topol.pdb" \
    --file_pattern '2JOF-0-c-alpha-*.dcd' \
    --protein_name trpcage \
    --output_dir   "${RUN_DIR}" \
    --exp_name     "${EXP_NAME}" \
    --timestep     0.2 \
    --seed         "${SEED}" \
    --model        schnet \
    --selection    'name CA' \
    --stride       1 \
    --lag_times    "${LAG}" \
    --n_states     5 \
    --no_discover_states \
    --max_retrains 0 \
    --no_warm_start_retrains \
    --hidden_dim            16 \
    --output_dim            16 \
    --n_interactions        4 \
    --n_neighbors           7 \
    --gaussian_expansion_dim 16 \
    --use_attention \
    --no_use_embedding \
    --clf_num_layers 1 \
    --clf_dropout    0 \
    --clf_norm       none \
    --init_method    xavier_normal \
    --lr           5e-4 \
    --weight_decay 1e-5 \
    --epochs       "${EPOCHS}" \
    --batch_size   1000 \
    --val_split    0.3 \
    --resume_training \
    --save_every   10 \
    --cache \
    ${ARM_FLAGS}
EXIT_CODE=$?

echo "============================================================"
echo "Finished: $(date)   Exit: ${EXIT_CODE}"
echo "Exit 0 does NOT mean results exist. Run:"
echo "  cluster_scripts/unicluster/audit.sh ${ARM_DIR}"
echo "============================================================"
exit ${EXIT_CODE}
