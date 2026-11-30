#!/bin/bash
# ===========================================================================
# Run on the WORKSTATION. Streams a dataset from hugin to the cluster.
#
# hugin and the cluster cannot see each other, so the data is piped through
# this machine (tar | ssh), and nothing is stored locally.
#
# Usage: cluster_scripts/unicluster/sync_data.sh <path under /mnt/hdd/data on hugin>
#   e.g. cluster_scripts/unicluster/sync_data.sh trpcage/DESRES-Trajectory_2JOF-0-c-alpha
# Lands in ~/pygv_data/<same path> on the cluster.
#
# Env overrides: SRC_HOST (default hugin), DST_HOST (default unicluster).
#
# DESRES trajectories are licensed (claude/PORTING.md section 6): confirm the
# licence allows a copy on the university cluster before syncing them.
# ===========================================================================
set -euo pipefail
REL="${1:?usage: $0 <path under /mnt/hdd/data>}"
SRC_HOST="${SRC_HOST:-hugin}"
DST_HOST="${DST_HOST:-unicluster}"

echo "Source size: $(ssh "${SRC_HOST}" "du -sh /mnt/hdd/data/${REL} | cut -f1")"
ssh "${SRC_HOST}" "tar -C /mnt/hdd/data -cf - '${REL}'" \
  | ssh "${DST_HOST}" "mkdir -p \$HOME/pygv_data && tar -C \$HOME/pygv_data -xf -"

# Verify: same file count and byte total on both ends.
COUNT='find . -type f | wc -l; find . -type f -printf "%s\n" | awk "{s+=\$1} END {print s}"'
SRC=$(ssh "${SRC_HOST}" "cd /mnt/hdd/data/${REL} && ${COUNT}" | tr '\n' ' ')
DST=$(ssh "${DST_HOST}" "cd \$HOME/pygv_data/${REL} && ${COUNT}" | tr '\n' ' ')
echo "files/bytes  hugin: ${SRC}  cluster: ${DST}"
[ "${SRC}" = "${DST}" ] && echo "VERIFIED" || { echo "MISMATCH"; exit 1; }
