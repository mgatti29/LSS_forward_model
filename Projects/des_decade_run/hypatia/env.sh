# Sourced by the Hypatia job scripts.  LSS_ENV: conda environment (prefix) with the package dependencies.
LFM=${LFM:-/share/lustre/mgatti/LSS_forward_model}
LSS_ENV=${LSS_ENV:-/share/lustre/mgatti/conda_envs/lss_py}
export DES_DECADE_INPUTS=${DES_DECADE_INPUTS:-/share/lustre/mgatti/des_decade_run_inputs}
# SC products of the production prescription lpor_v2 + DECADE C0.3 masks (config/large_inputs.json sc_products;
# not read by the historical prescription)
export DES_DECADE_SC_PRODUCTS=${DES_DECADE_SC_PRODUCTS:-/share/lustre/mgatti/des_decade_run_inputs/sc_noise_unified_v2_production}
[[ -x "$LSS_ENV/bin/python" ]] || { echo "no python in LSS_ENV=$LSS_ENV" >&2; exit 1; }
module purge 2>/dev/null || true
export PATH="$LSS_ENV/bin:$PATH" PYTHONNOUSERSITE=1
PY="$LSS_ENV/bin/python"
# threads per worker (numpy / healpy OpenMP): cores of the task / simulations in parallel
threads=$(( ${SLURM_CPUS_PER_TASK:-$(nproc)} / ${WORKERS:-1} ))
(( threads > 0 )) || threads=1
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads NUMEXPR_MAX_THREADS=$threads
