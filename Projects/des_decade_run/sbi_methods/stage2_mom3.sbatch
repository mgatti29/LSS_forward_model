#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 04:00:00 -J sbim_m3
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# Stage 2: incremental information of third moments. Stage-1 winners only: mixed IA, (Om,s8) targets,
# mse_joint and VMIM k=4, per sample, SGC+NGC and all four (direct), on mom2+mom3; compare with the stage-1 mom2 runs.
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
export OMP_NUM_THREADS=8
SETS=("DESY6" "BFD" "SGC" "NGC" "SGC NGC" "DESY6 BFD SGC NGC")
for s in "${SETS[@]}"; do
  $PY -u compress.py --samples $s --stats mom2 mom3 --ia mixed --method mse_joint --targets cos &
  $PY -u compress.py --samples $s --stats mom2 mom3 --ia mixed --method vmim --targets cos --k 4 &
  $PY -u compress.py --samples $s --stats mom3 --ia mixed --method vmim --targets cos --k 4 &
done
wait
for s in "${SETS[@]}"; do n=${s// /+}
  $PY -u infer.py --comp ${n}__mom2+mom3__mixed__mse_joint__cos --ia mixed --K 3 --threads 8 &
  $PY -u infer.py --comp ${n}__mom2+mom3__mixed__vmim__cos_k4 --ia mixed --K 3 --threads 8 &
  $PY -u infer.py --comp ${n}__mom3__mixed__vmim__cos_k4 --ia mixed --K 3 --threads 8 &
done
wait
