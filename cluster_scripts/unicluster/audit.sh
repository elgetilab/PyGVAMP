#!/bin/bash
# ===========================================================================
# Audit a finished array before computing ANY statistic from it.
# Exit 0 does not mean results exist (claude/PORTING.md section 5): four
# separate failures in this project exited 0 with complete-looking output.
#
# Usage (on master01):  cluster_scripts/unicluster/audit.sh <arm dir>
#   e.g. cluster_scripts/unicluster/audit.sh ~/pygv_experiments/trpcage_gap_v1/baseline
# Arm dir layout: <arm dir>/seed_XX/exp_*/ (as written by trpcage_gap_array.sh)
# Exits 1 if any seed fails a check.
# ===========================================================================
source "${HOME}/PyGVAMP/cluster_scripts/unicluster/env.sh"

ARM_DIR="${1:?usage: $0 <arm dir>}"
[ -d "${ARM_DIR}" ] || { echo "no such directory: ${ARM_DIR}"; exit 1; }

BAD=0
printf "%-10s %-9s %-9s %-6s %-6s %s\n" seed training analysis NaN OOM note
for SEED_DIR in "${ARM_DIR}"/seed_*; do
    EXP=$(ls -d "${SEED_DIR}"/exp_* 2>/dev/null | tail -1)
    SEED=$(basename "${SEED_DIR}")
    if [ -z "${EXP}" ]; then
        printf "%-10s %s\n" "${SEED}" "NO EXPERIMENT DIR"; BAD=1; continue
    fi

    TRAIN=$(find "${EXP}/training" -name training_complete.json 2>/dev/null | wc -l)
    ANLY=$("${PYGV_PY}" -c "
import json,sys
try: d=json.load(open('${EXP}/pipeline_summary.json'))
except Exception: print('none'); sys.exit()
print(len(d.get('analysis_completed') or []))" 2>/dev/null)

    # Training log + this seed's Slurm logs (exp name is in the .out banner).
    LOGS=$(ls "${EXP}"/logs/*.txt 2>/dev/null; grep -l "$(basename "${EXP}")" "${PYGV_LOGS}"/*.out 2>/dev/null)
    NAN=0; OOM=0
    if [ -n "${LOGS}" ]; then
        NAN=$(cat ${LOGS} | grep -c 'NaN values detected')
        OOM=$(cat ${LOGS} | grep -ci 'out of memory')
    fi

    NOTE=""
    [ "${TRAIN}" -ge 1 ] || NOTE="${NOTE} no-training-marker"
    { [ "${ANLY}" != "none" ] && [ "${ANLY}" -ge 1 ]; } || NOTE="${NOTE} no-analysis"
    [ "${NAN}" -eq 0 ] || NOTE="${NOTE} NaN!"
    [ "${OOM}" -eq 0 ] || NOTE="${NOTE} OOM!"
    [ -z "${NOTE}" ] || BAD=1
    printf "%-10s %-9s %-9s %-6s %-6s %s\n" "${SEED}" "${TRAIN}" "${ANLY}" "${NAN}" "${OOM}" "${NOTE:- ok}"
done

echo
echo "Also check by eye: no seed at VAMP-2 == 1.0 exactly (rank-1 collapse)."
[ ${BAD} -eq 0 ] && echo "AUDIT PASSED" || echo "AUDIT FAILED - do not aggregate until explained"
exit ${BAD}
