#!/bin/bash
# ===========================================================================
# Full-frame kinetics re-analysis of the reported runs, on the university
# cluster. One array task per experiment dir in rerun_fullframe_exp_dirs.txt
# (hugin paths; mapped to $PYGV_EXP/ff_rerun/ here).
#
# Why: old ITS/CK came from a non-contiguous 50k-frame subsample and are not
# time-calibrated (NEXT_STEPS.md item 1). rerun_analysis_fullframe.py takes
# every setting from each run's own config.yaml and writes to
# <exp_dir>/analysis_fullframe/; analysis/ is not touched.
#
# Data and experiments come from hugin via sync_rerun.sh (run that first).
# --path_map points the configs' /mnt/hdd/data paths at $PYGV_DATA and reuses
# each run's dataset cache.
#
# Code: FF_SRC (default $HOME/PyGVAMP) on PYTHONPATH, ahead of the editable
# install.
#
# Submit (from master01, one task first):
#   sbatch --array=0 cluster_scripts/unicluster/rerun_fullframe_array.sh
#   sbatch --array=1-90%4 cluster_scripts/unicluster/rerun_fullframe_array.sh
# ===========================================================================
#SBATCH --job-name=ff_anly
#SBATCH --partition=4090,3080
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/work/home/mfischer/pygv_experiments/logs/ff_anly_%A_%a.out
#SBATCH --error=/work/home/mfischer/pygv_experiments/logs/ff_anly_%A_%a.err

source "${HOME}/PyGVAMP/cluster_scripts/unicluster/env.sh"
SRC="${FF_SRC:-${PYGV_SRC}}"
export PYTHONPATH="${SRC}:${PYTHONPATH:-}"
LIST="${SRC}/cluster_scripts/rerun_fullframe_exp_dirs.txt"

if [ -z "${SLURM_ARRAY_TASK_ID}" ]; then
    echo "ERROR: submit as an array job"; exit 1
fi
HUGIN_DIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${LIST}")
EXP_DIR="${PYGV_EXP}/ff_rerun/${HUGIN_DIR#/mnt/hdd/experiments/}"
if [ -z "${HUGIN_DIR}" ] || [ ! -f "${EXP_DIR}/config.yaml" ]; then
    echo "ERROR: task ${SLURM_ARRAY_TASK_ID}: no synced experiment at '${EXP_DIR}' (run sync_rerun.sh)"; exit 1
fi

echo "============================================================"
echo "Full-frame re-analysis, task ${SLURM_ARRAY_TASK_ID}"
echo "Exp:      ${EXP_DIR}"
echo "Src:      ${SRC} ($(cat "${SRC}/REVISION" 2>/dev/null || echo 'no REVISION'))"
pygv_banner
echo "============================================================"

cd /tmp   # never import pygv from a CWD that shadows SRC
"${PYGV_PY}" "${SRC}/cluster_scripts/rerun_analysis_fullframe.py" \
    --path_map "/mnt/hdd/data=${PYGV_DATA}" \
    "${EXP_DIR}"
EXIT_CODE=$?
echo "Finished: $(date)  exit ${EXIT_CODE}"
exit ${EXIT_CODE}
