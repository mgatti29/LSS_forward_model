#!/usr/bin/env bash
# Build the lss-forward-model conda environment on CESGA FinisTerrae III.
#
# Run on a compute node (login-node NFS can stall large extractions):
#   srun -A cscot -p short -n 1 -c 4 --mem=16G -t 2:00:00 --pty bash build_env.sh
#
# The environment goes on $STORE (persistent across jobs, 500 GB quota).
# Conda package cache is redirected to LUSTRE to spare HOME quota.
set -euo pipefail

STORE="${STORE:?STORE env var not set}"
LUSTRE="${LUSTRE:?LUSTRE env var not set}"

ENV_DIR="$STORE/conda_envs/lss_py"
PKGS_DIR="$LUSTRE/conda_pkgs"
LFM="$(cd "$(dirname "$0")/../../.." && pwd)"

echo "=== CESGA lss-forward-model environment build ==="
echo "target:  $ENV_DIR"
echo "pkgs:    $PKGS_DIR"
echo "package: $LFM ($(git -C "$LFM" rev-parse --short HEAD))"

# Redirect package cache to LUSTRE
mkdir -p "$PKGS_DIR"
conda config --env --set pkgs_dirs "$PKGS_DIR" 2>/dev/null || true
export CONDA_PKGS_DIRS="$PKGS_DIR"

if [[ -d "$ENV_DIR" ]]; then
    echo "WARNING: $ENV_DIR already exists. Remove it first to rebuild."
    echo "  rm -rf $ENV_DIR"
    exit 1
fi

echo ""
echo "--- Step 1: create base environment (conda-forge, Python 3.11) ---"
mamba create -y -p "$ENV_DIR" -c conda-forge --override-channels \
    python=3.11 \
    "numpy=2.2" \
    "scipy>=1.12,<2" \
    "pandas>=2,<3" \
    "astropy>=6,<8" \
    "h5py>=3.10,<4" \
    "healpy>=1.17,<2" \
    "camb=1.5.9" \
    "pyccl>=3.1.2,<4" \
    "pyarrow>=15,<20" \
    "joblib>=1.4,<2" \
    "threadpoolctl>=3,<4" \
    "mpi4py>=4,<5" \
    "matplotlib>=3.8,<4" \
    "ducc0>=0.34" \
    numba \
    pigz \
    tqdm \
    "ipykernel>=6,<7" \
    "jupyterlab>=4,<5" \
    "pip>=24"

echo ""
echo "--- Step 2: pip packages (GLASS, BaryonForge, cosmology, colossus, frogress) ---"
"$ENV_DIR/bin/pip" install --no-deps \
    "cosmology==2022.10.9" \
    "frogress>=0.10,<1" \
    "colossus>=1.3.6,<2" \
    "git+https://github.com/glass-dev/glass.git@67a0af1bd" \
    "git+https://github.com/DhayaaAnbajagane/BaryonForge.git@25e2e002201b9f47aaec1c309538bb5291b6deec"

echo ""
echo "--- Step 3: install LSS_forward_model in editable mode ---"
"$ENV_DIR/bin/pip" install --no-deps -e "$LFM"

echo ""
echo "--- Step 4: verify critical imports ---"
"$ENV_DIR/bin/python" -c "
import numpy as np; print(f'numpy {np.__version__}')
import scipy; print(f'scipy {scipy.__version__}')
import healpy; print(f'healpy {healpy.__version__}')
import camb; print(f'camb {camb.__version__}')
import pyccl; print(f'pyccl {pyccl.__version__}')
import glass; print(f'glass {glass.__version__}')
import BaryonForge; print('BaryonForge OK')
import ducc0; print('ducc0 OK')
import numba; print(f'numba {numba.__version__}')
import LSS_forward_model; print('LSS_forward_model OK')
print('All imports passed.')
"

echo ""
echo "=== Environment built at $ENV_DIR ==="
echo "Activate with:  conda activate $ENV_DIR"
du -sh "$ENV_DIR"
