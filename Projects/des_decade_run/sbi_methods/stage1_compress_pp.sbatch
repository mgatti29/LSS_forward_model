#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 04:00:00 -J sbim_pp
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# Stage 1, block A: historical per-parameter MSE compressions of mom2 for one IA mode ($1).
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
export OMP_NUM_THREADS=1
ia=$1
for s in "DESY6" "BFD" "SGC" "NGC" "SGC NGC" "DESY6 BFD SGC NGC"; do
  $PY -u compress.py --samples $s --stats mom2 --ia $ia --method mse_pp --targets hist --grid reduced --epochs 300 --procs 128
done
