#!/bin/bash
# ===========================================================================
# Run on the WORKSTATION. Pushes the committed tree to the cluster.
#
# Ships `git archive HEAD` (committed state only, same rule as hugin's module
# install) so every cluster result traces to a commit, and writes REVISION
# so the job banners can print it. Refuses to run with uncommitted changes
# under pygv/ or cluster_scripts/, since those would silently not ship.
#
# Usage: cluster_scripts/unicluster/sync_code.sh [ssh host alias, default unicluster]
# ===========================================================================
set -euo pipefail
HOST="${1:-unicluster}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "${REPO}"

if ! git diff --quiet HEAD -- pygv cluster_scripts pyproject.toml; then
    echo "ERROR: uncommitted changes in pygv/, cluster_scripts/ or pyproject.toml. Commit first:"
    git status --short -- pygv cluster_scripts pyproject.toml
    exit 1
fi

REV="$(git rev-parse --short HEAD) $(git log -1 --format=%cs) $(git log -1 --format=%s | cut -c1-60)"
echo "Syncing ${REV} -> ${HOST}:PyGVAMP"

# Extract into a fresh dir and swap, so deleted files do not linger.
git archive --format=tar HEAD -- pygv cluster_scripts tests pyproject.toml README.md \
  | ssh "${HOST}" "set -e
      rm -rf \$HOME/PyGVAMP.new && mkdir -p \$HOME/PyGVAMP.new
      tar -xf - -C \$HOME/PyGVAMP.new
      echo '${REV}' > \$HOME/PyGVAMP.new/REVISION
      rm -rf \$HOME/PyGVAMP.old
      [ -d \$HOME/PyGVAMP ] && mv \$HOME/PyGVAMP \$HOME/PyGVAMP.old
      mv \$HOME/PyGVAMP.new \$HOME/PyGVAMP
      rm -rf \$HOME/PyGVAMP.old
      chmod +x \$HOME/PyGVAMP/cluster_scripts/unicluster/*.sh
      mkdir -p \$HOME/pygv_experiments/logs \$HOME/pygv_data
      cd /tmp && \$HOME/envs/pygvamp/bin/python -c 'import pygv; print(\"pygv importable from\", pygv.__file__)'
      cat \$HOME/PyGVAMP/REVISION"
