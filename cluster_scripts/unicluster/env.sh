# ===========================================================================
# Shared settings for jobs on the university cluster (master01, Slurm 20.02).
# Sourced by every sbatch script in this directory. Do not run directly.
#
# How this cluster differs from hugin (see claude/PORTING.md):
#   - Whole GPUs (--gres=gpu:1), no shard GRES. Partitions 4090 (2x RTX 4090
#     24 GB/node), 3080 (4x 10 GB), 2080 (4x 8 GB); 72 CPU / ~95 GB per node.
#   - CentOS 7 / glibc 2.17: torch is pinned at 2.5.1+cu121 in a plain venv.
#     `conda` (shell function and repo.anaconda.com) is broken on this account;
#     never `module load anaconda` in jobs, call the venv python directly.
#   - No `module load pygvamp`: jobs run the rsynced source tree in
#     $HOME/PyGVAMP (editable install). REVISION in that tree records which
#     commit was synced (written by sync_code.sh).
#   - Slurm accounting DB (sacct/sacctmgr) is unreachable from master01.
#   - DefMemPerNode is 4 GB: always pass --mem.
#   - Shared with other groups. Keep array throttles modest (%4).
# ===========================================================================

export PYGV_SRC="${HOME}/PyGVAMP"
export PYGV_PY="${HOME}/envs/pygvamp/bin/python"
export PYGV_DATA="${HOME}/pygv_data"
export PYGV_EXP="${HOME}/pygv_experiments"
export PYGV_LOGS="${PYGV_EXP}/logs"

# Run the CLI through the venv python, never whatever `pygvamp` is on PATH.
pygvamp() { "${PYGV_PY}" -m pygv.pipe.master_pipeline "$@"; }

# Fail loudly before any heavy work if the environment is not what we expect.
#   $1.. : CLI flags that must exist in `pygvamp --help`
pygv_preflight() {
    if [ ! -x "${PYGV_PY}" ]; then
        echo "PREFLIGHT ERROR: venv python missing at ${PYGV_PY}"; return 1
    fi
    if ! "${PYGV_PY}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        echo "PREFLIGHT ERROR: torch sees no CUDA device on $(hostname)"; return 1
    fi
    local help
    help=$(cd /tmp && pygvamp --help 2>&1)
    for flag in "$@"; do
        if ! grep -q -- "${flag}" <<< "${help}"; then
            echo "PREFLIGHT ERROR: synced pygv lacks ${flag}. Re-run sync_code.sh."; return 1
        fi
    done
    return 0
}

pygv_banner() {
    echo "Code:     $(cat "${PYGV_SRC}/REVISION" 2>/dev/null || echo 'REVISION missing - unknown commit')"
    echo "GPU:      $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
    echo "Node:     $(hostname)   Job: ${SLURM_JOB_ID:-none}   Attempt: ${SLURM_RESTART_COUNT:-0}"
    echo "Start:    $(date)"
}
