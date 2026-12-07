#!/usr/bin/env bash
# Source this to activate the LSS forward model environment on CESGA FinisTerrae III.
# usage: source cesga/env.sh

STORE="${STORE:?STORE env var not set}"
ENV_DIR="$STORE/conda_envs/lss_py"

if [[ ! -d "$ENV_DIR" ]]; then
    echo "ERROR: environment not found at $ENV_DIR" >&2
    echo "  Run build_env.sh first (on a compute node)." >&2
    return 1 2>/dev/null || exit 1
fi

# Activate conda
eval "$(conda shell.bash hook)"
conda activate "$ENV_DIR"

export PYTHONNOUSERSITE=1

# Thread control: set to SLURM_CPUS_PER_TASK if inside a job, else 1
_NCPU="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$_NCPU"
export OPENBLAS_NUM_THREADS="$_NCPU"
export MKL_NUM_THREADS="$_NCPU"
export NUMEXPR_MAX_THREADS="$_NCPU"
unset _NCPU
