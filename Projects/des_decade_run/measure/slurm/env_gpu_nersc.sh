# NERSC Perlmutter site environment of measure_gpu.py (copy of env_gpu_template.sh with the m5099 locations).
# LFM, MOCKS_BASE, STATS_BASE may be overridden from the calling shell.
LFM=${LFM:?set LFM to the LSS_forward_model clone used for production (GitHub main)}
MOCKS_BASE=${MOCKS_BASE:?set MOCKS_BASE: <MOCKS_BASE>/runs<SUITE>/run<NNN>/mock_*.npy}
STATS_BASE=${STATS_BASE:?set STATS_BASE: outputs <STATS_BASE>/production/<suite>/<run>/}
MEASURE=$LFM/Projects/des_decade_run/measure
PYTHON=${PYTHON:-/global/cfs/cdirs/m5099/gpu_envs/st_gpu/bin/python}       # JAX x64, ducc0 cuda-sht, pixell jax, PixPoint 8.1.0
export SPHERICAL_ST_REPO=${SPHERICAL_ST_REPO:-/global/cfs/cdirs/m5099/gpu_envs/spherical_st_des}   # somapy 4774821
export I3PCF_PAIRS_DIR=${I3PCF_PAIRS_DIR:-/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB}
export I3PCF_PAIRS_FD03_DIR=${I3PCF_PAIRS_FD03_DIR:-/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB_fd03_v1}   # NGC/SGC on the C0.3 footprint (statistics.i3pcf.pairs_cut)
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
export PYTHONPATH=$LFM${PYTHONPATH:+:$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async                # required (see GPU_ENVIRONMENT.md)
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$PSCRATCH/.nv/ComputeCache}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$PSCRATCH/jax_cache}
export PREFETCH=${PREFETCH:-2} PREP_THREADS=${PREP_THREADS:-8}   # 4 GPUs x 2 x 8 = 64 cores per node
module load cudatoolkit/12.9 2>/dev/null || true
mkdir -p "$CUDA_CACHE_PATH" "$JAX_COMPILATION_CACHE_DIR"
