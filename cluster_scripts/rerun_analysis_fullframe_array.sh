#!/bin/bash
# ===========================================================================
# Full-frame kinetics re-analysis of the reported runs (hugin Slurm array).
# One task per experiment dir listed in rerun_fullframe_exp_dirs.txt.
#
# The old ITS/CK came from a non-contiguous 50k-frame subsample and are not
# time-calibrated (NEXT_STEPS.md item 1). rerun_analysis_fullframe.py takes
# every setting from each run's own config.yaml and writes to
# <exp_dir>/analysis_fullframe/ — the original analysis/ is left untouched.
#
# Code: the pygvamp module's environment with PYTHONPATH pointing at a
# checkout of the current code (PYGVAMP_SRC, default ~/PyGVAMP_fullframe).
#
# Not used for the 2026-12-02 re-run (hugin GPUs busy; see
# cluster_scripts/unicluster/rerun_fullframe_array.sh). Kept for hugin runs.
#
# Submit (one task first, then the rest):
#   sbatch --array=0 cluster_scripts/rerun_analysis_fullframe_array.sh
#   N=$(($(wc -l < cluster_scripts/rerun_fullframe_exp_dirs.txt) - 1))
#   sbatch --array=1-${N}%4 cluster_scripts/rerun_analysis_fullframe_array.sh
# ===========================================================================
#SBATCH --job-name=ff_anly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gputraining
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=INFINITE
#SBATCH --output=/mnt/hdd/experiments/logs/ff_anly_%A_%a.out
#SBATCH --error=/mnt/hdd/experiments/logs/ff_anly_%A_%a.err

module purge
source /etc/profile.d/modules.sh
module load cuda/12.8
module load pygvamp/1.0.0

SRC="${PYGVAMP_SRC:-$HOME/PyGVAMP_fullframe}"
export PYTHONPATH="${SRC}:${PYTHONPATH}"
LIST="${SRC}/cluster_scripts/rerun_fullframe_exp_dirs.txt"

if [ -z "${SLURM_ARRAY_TASK_ID}" ]; then
    echo "ERROR: submit as an array job"; exit 1
fi
EXP_DIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${LIST}")
if [ -z "${EXP_DIR}" ] || [ ! -d "${EXP_DIR}" ]; then
    echo "ERROR: no experiment dir for task ${SLURM_ARRAY_TASK_ID}: '${EXP_DIR}'"; exit 1
fi

echo "Task ${SLURM_ARRAY_TASK_ID}  job ${SLURM_JOB_ID}  node $(hostname)  $(date)"
echo "Code:   ${SRC} ($(cat "${SRC}/REVISION" 2>/dev/null || echo 'no REVISION'))"
echo "Exp:    ${EXP_DIR}"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"

python "${SRC}/cluster_scripts/rerun_analysis_fullframe.py" "${EXP_DIR}"
EXIT_CODE=$?
echo "Finished $(date)  exit ${EXIT_CODE}"
exit ${EXIT_CODE}
