#!/bin/bash
# ===========================================================================
# Run on the WORKSTATION. Copies what the full-frame re-analysis needs from
# hugin to the cluster (hugin's GPUs were busy, 2026-12-01).
#
#   1. trajectories   -> ~/pygv_data/<path under /mnt/hdd/data>
#   2. experiment dirs, as an explicit file list: config.yaml, prep stats and
#      topologies, the analysed best_model.pt (+ training marker) and the
#      analysis/<name>/ directory names. Not the per-epoch checkpoints or the
#      in-training attention/embedding dumps (GBs per model; copying whole
#      dirs took >8 h for the first few campaigns).
#                     -> ~/pygv_experiments/ff_rerun/<path under /mnt/hdd/experiments>
#   3. each distinct dataset cache once -> ~/pygv_experiments/ff_rerun/_caches/,
#      linked into every experiment's cache/ under its original name.
#      rerun_analysis_fullframe.py --path_map then links it under the hash
#      of the moved trajectory paths.
#
# Usage: [STEPS="2 3"] cluster_scripts/unicluster/sync_rerun.sh [exp_list]
#   exp_list defaults to cluster_scripts/rerun_fullframe_exp_dirs.txt
#   STEPS defaults to "1 2 3"
#
# DESRES trajectories are licensed (claude/PORTING.md section 6).
# ===========================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
LIST="${1:-cluster_scripts/rerun_fullframe_exp_dirs.txt}"
SRC_HOST="${SRC_HOST:-hugin}"
DST_HOST="${DST_HOST:-unicluster}"
DST_EXP='$HOME/pygv_experiments/ff_rerun'
STEPS="${STEPS:-1 2 3}"
step() { [[ " ${STEPS} " == *" $1 "* ]]; }

pipe() {  # pipe <remote tar args on hugin> <dest dir on cluster>
    ssh "${SRC_HOST}" "tar $1" | ssh "${DST_HOST}" "mkdir -p $2 && tar -C $2 -xf -"
}

if step 1; then
echo "== 1. trajectories"
for rel in trpcage/DESRES-Trajectory_2JOF-0-c-alpha villin/DESRES-Trajectory_2F4K-0-c-alpha \
           alanine ntl9 ab42/trajectories/red; do
    echo "   ${rel}"
    pipe "-C /mnt/hdd/data -cf - ${rel}" '$HOME/pygv_data'
done
echo "   a3d (symlinked trajectory dirs, dereferenced)"
pipe "-C /mnt/hdd/data -chf - a3d" '$HOME/pygv_data'
echo "   julia_ATR (d125d/cutted_dt_1ns.xtc and topologies only)"
pipe "-C /mnt/hdd/data -cf - \$(cd /mnt/hdd/data && find julia_ATR -path '*d125d/cutted_dt_1ns.xtc' -o -path '*d125d/*.pdb')" '$HOME/pygv_data'
fi

REL=$(sed 's#^/mnt/hdd/experiments/##' "${LIST}" | tr '\n' ' ')
if step 2; then
echo "== 2. experiment dirs"
# Built on hugin: one line per file or (empty) directory to copy.
FILES=$(ssh "${SRC_HOST}" "cd /mnt/hdd/experiments && for d in ${REL}; do
    echo \$d/config.yaml
    ls \$d/preparation/*/*.json \$d/preparation/*/*.pdb 2>/dev/null
    mkdir_list=\$(ls -d \$d/analysis/*/ 2>/dev/null)
    for a in \$mkdir_list; do
        echo \${a%/}
        name=\$(basename \$a)
        m=\$(ls \$d/training/\$name/*/models/best_model.pt 2>/dev/null | sort | tail -1)
        [ -n \"\$m\" ] || m=\$(ls \$d/training/\$name/best_model.pt 2>/dev/null)
        [ -n \"\$m\" ] && echo \$m && ls \$(dirname \$m)/training_complete.json 2>/dev/null
    done
done; true")  # older runs have no training_complete.json: ls fails, that is fine
echo "   $(wc -l <<< "${FILES}") entries"
ssh "${SRC_HOST}" "cd /mnt/hdd/experiments && tar --no-recursion -cf - -T -" <<< "${FILES}" \
  | ssh "${DST_HOST}" "mkdir -p ${DST_EXP} && tar -C ${DST_EXP} -xf -"
fi

if step 3; then
echo "== 3. dataset caches"
CACHES=$(ssh "${SRC_HOST}" "cd /mnt/hdd/experiments && for d in ${REL}; do ls \$d/cache/*.pkl 2>/dev/null; done")
declare -A FIRST
for c in ${CACHES}; do
    n=$(basename "$c")
    [ -n "${FIRST[$n]:-}" ] || FIRST[$n]="$c"
done
for n in "${!FIRST[@]}"; do
    if ssh "${DST_HOST}" "test -f ${DST_EXP}/_caches/${n}"; then
        echo "   have ${n}"
    else
        echo "   copy ${n}"
        ssh "${SRC_HOST}" "tar -C \$(dirname /mnt/hdd/experiments/${FIRST[$n]}) -cf - ${n}" \
          | ssh "${DST_HOST}" "mkdir -p ${DST_EXP}/_caches && tar -C ${DST_EXP}/_caches -xf -"
    fi
done
for c in ${CACHES}; do
    echo "mkdir -p ${DST_EXP}/$(dirname "$c")"
    echo "ln -sfn ${DST_EXP}/_caches/$(basename "$c") ${DST_EXP}/$c"
done | ssh "${DST_HOST}" bash
fi

echo "== verify"
ssh "${DST_HOST}" "cd ${DST_EXP} && for d in ${REL}; do [ -f \$d/config.yaml ] && ls \$d/cache/*.pkl >/dev/null 2>&1 && [ -d \$d/analysis ] || echo MISSING \$d; done; du -sh --apparent-size . _caches \$HOME/pygv_data"
echo "done"
