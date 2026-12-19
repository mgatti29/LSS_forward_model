#!/bin/bash
# Launch K measure_mocks.py workers on this node (T OpenMP threads each); extra arguments go to the driver.
# Under Slurm one `srun -n K` step (distinct cores per worker; workers take tasks SLURM_PROCID::K), elsewhere K
# background processes with --worker i/K.  Inside a batch job on Perlmutter (128 cores):  run_measure.sh 64 2 SIM... (benchmark optimum, see README)
# usage: run_measure.sh K T SIM_DIR [SIM_DIR ...] [measure_mocks.py options]
#   PYTHON (default: python in PATH), LFM_SCRATCH (scratch root) and CPUS_PER_WORKER (srun -c; default 2T for
#   2-way SMT as on Perlmutter, use T on nodes without hyperthreading) can be set in the environment.
set -eu
K=$1; T=$2; shift 2
PY=${PYTHON:-python}
DRV=$(dirname "$(readlink -f "$0")")/measure_mocks.py
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
if [ -n "${SLURM_JOB_ID:-}" ] && command -v srun > /dev/null; then
  srun -n "$K" -c "${CPUS_PER_WORKER:-$((2*T))}" --cpu-bind=cores "$PY" -u "$DRV" "$@"
else
  pids=()
  for i in $(seq 0 $((K-1))); do "$PY" -u "$DRV" "$@" --worker "$i/$K" > "measure_worker$i.log" 2>&1 & pids+=($!); done
  status=0; for p in "${pids[@]}"; do wait "$p" || status=1; done; exit $status
fi
