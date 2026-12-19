# Site environment of the GPU measurement jobs (measure_gpu.py): copy to <site>/env_gpu.sh, edit, and pass it as
# MEASURE_ENV=/path/env_gpu.sh to submit_measure_gpu.sh.  Requirements: docs/GPU_ENVIRONMENT.md in this directory.
LFM=${LFM:-/path/to/LSS_forward_model}                       # git clone (GitHub main)
MOCKS_BASE=${MOCKS_BASE:-/path/to/mocks}                     # <MOCKS_BASE>/runs<SUITE>/run<NNN>/mock_*.npy
STATS_BASE=${STATS_BASE:-/path/to/des_decade_stats}          # outputs: <STATS_BASE>/<stage>/runs<SUITE>/run<NNN>/
MEASURE=$LFM/Projects/des_decade_run/measure
# GPU python environment (JAX x64 + ducc0 'cuda-sht' XLA handlers + pixell 'jax' branch + healpy; see GPU_ENVIRONMENT.md)
PYTHON=${PYTHON:-/path/to/gpu_env/bin/python}
# Megan Zhao's somapy (https://github.com/meganzyf/spherical_st_des, commit recorded in every output)
export SPHERICAL_ST_REPO=${SPHERICAL_ST_REPO:-/path/to/spherical_st_des}
export I3PCF_PAIRS_DIR=${I3PCF_PAIRS_DIR:-/path/to/i3pcf_pairs/pixpoint_8.1.0_planB}   # i3PCF: the 16 production pair files, copied + verified (config/I3PCF_PAIRS.md, slurm/verify_i3pcf_pairs.sh --full)
export I3PCF_PAIRS_FD03_DIR=${I3PCF_PAIRS_FD03_DIR:-/path/to/i3pcf_pairs/pixpoint_8.1.0_planB_fd03_v1}   # i3PCF: the 8 NGC/SGC files of the DECADE C0.3 footprint (statistics.i3pcf.pairs_cut; verify_i3pcf_pairs.sh --full --list i3pcf_pairs_fd03_v1)
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
export PYTHONPATH=$LFM${PYTHONPATH:+:$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false                   # JAX allocates on demand (ducc's CUDA scratch lives outside its pool)
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async                # required: XLA and ducc's CUDA transforms share CUDA's stream-ordered pool
                                                              # (the default BFC pool hoards freed memory: complex refine 4 OOMs on 40 GB)
# caches on a fast shared file system, NOT $HOME (slow NFS homes stall start-up for minutes)
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-/path/to/scratch/.nv/ComputeCache}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/path/to/scratch/jax_cache}
# CPU threads: each GPU process runs PREFETCH workers x PREP_THREADS (healpy mass maps) next to the GPU
export PREFETCH=${PREFETCH:-2} PREP_THREADS=${PREP_THREADS:-8}
# site modules, e.g. NERSC Perlmutter: module load cudatoolkit/12.9; CESGA FT3: module load cuda/12.x (any CUDA 12 runtime)
mkdir -p "$CUDA_CACHE_PATH" "$JAX_COMPILATION_CACHE_DIR"
