#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 03:00:00 -J sbim_nn
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# Stage 1, block A: joint-MSE and VMIM compressions of mom2 (8 threads each, 30 in parallel).
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
export OMP_NUM_THREADS=8
jobs=()
for s in "DESY6" "BFD" "SGC" "NGC" "SGC NGC" "DESY6 BFD SGC NGC"; do
  for ia in nla halo mixed; do jobs+=("--samples $s --ia $ia --method vmim --targets cos --k 4"); done
  jobs+=("--samples $s --ia mixed --method mse_joint --targets cos")
  jobs+=("--samples $s --ia mixed --method mse_joint --targets hist")
done
for j in "${jobs[@]}"; do $PY -u compress.py --stats mom2 $j & done
wait
