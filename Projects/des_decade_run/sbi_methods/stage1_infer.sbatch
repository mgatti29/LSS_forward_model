#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 04:00:00 -J sbim_inf
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# Stage 1, block B: NPE ensembles (K=3) and held-out evaluation, 8 threads each, 30 in parallel.
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
export OMP_NUM_THREADS=8
J=()
SETS=("DESY6" "BFD" "SGC" "NGC" "SGC+NGC" "DESY6+BFD+SGC+NGC")
for s in "${SETS[@]}"; do
  for ia in nla halo mixed; do
    J+=("--comp ${s}__mom2__${ia}__mse_pp__hist --ia $ia")              # IA comparison (historical compressor)
    J+=("--comp ${s}__mom2__${ia}__vmim__cos_k4 --ia $ia")              # IA comparison (VMIM)
  done
  J+=("--comp ${s}__mom2__mixed__mse_joint__cos --ia mixed")
  J+=("--comp ${s}__mom2__mixed__mse_joint__hist --ia mixed")
done
for m in mse_pp__hist vmim__cos_k4 mse_joint__hist; do                  # separate compression + joint NPE
  J+=("--comp SGC__mom2__mixed__$m NGC__mom2__mixed__$m --ia mixed")
  J+=("--comp DESY6__mom2__mixed__$m BFD__mom2__mixed__$m SGC__mom2__mixed__$m NGC__mom2__mixed__$m --ia mixed")
done
for m in mse_pp__hist vmim__cos_k4; do for ia in nla halo; do
  J+=("--comp SGC__mom2__${ia}__$m NGC__mom2__${ia}__$m --ia $ia")
done; done
n=0
for j in "${J[@]}"; do $PY -u infer.py $j --K 3 --threads 8 & n=$((n+1)); if (( n % 30 == 0 )); then wait; fi; done
wait
