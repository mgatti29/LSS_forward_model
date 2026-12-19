#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 06:00:00 -J sbim_s3
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# usage: sbatch stage3_run.sbatch LIST1 [LIST2 ...]  (command lists, run in order, each with xargs -P $P)
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
P=${P:-30}
for f in "$@"; do
  echo "=== $f $(date)"; envsubst '$PY' < $f | xargs -P $P -I{} bash -c "{}"
done
echo "=== done $(date)"
