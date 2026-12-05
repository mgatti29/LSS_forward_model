#!/bin/bash
# Node throughput benchmark of measure_mocks.py: K concurrent workers x T OpenMP threads in ONE srun step (distinct
# cores per worker; separate `srun --overlap` steps all land on the same cores), one full task (all sets, all CPU
# statistics) per worker: worker w takes task w mod 16 of one simulation (2 models x 2 baryon draws x 4 rotations),
# with its own --out; node memory sampled every 5 s.  usage: bench_node.sh JOBID SIM_DIR OUTROOT "K1:T1 K2:T2 ..."
set -u
JOBID=$1; SIM=$2; ROOT=$3; CONFIGS=$4
# PYTHON (default: NERSC pyccl_env), CPUS_PER_WORKER_FACTOR (srun -c = factor x T; 2 on SMT nodes as Perlmutter),
# STATS (space-separated statistics; default: the configured CPU statistics)
PY=${PYTHON:-/global/cfs/cdirs/m5099/env/pyccl_env/bin/python}
DRV=$(dirname "$(readlink -f "$0")")/../measure_mocks.py
F=${CPUS_PER_WORKER_FACTOR:-2}
STATARG=${STATS:+--stats $STATS}
export PYTHONWARNINGS=ignore
for KT in $CONFIGS; do
  K=${KT%:*}; T=${KT#*:}; D=$ROOT/K${K}_T${T}; mkdir -p $D
  srun --jobid=$JOBID -n1 -c2 --overlap bash -c "while true; do echo \$(date +%s) \$(free -m | awk '/Mem:/{print \$3}'); sleep 5; done" > $D/mem.log &
  MEM=$!
  t0=$(date +%s)
  OMP_NUM_THREADS=$T srun --jobid=$JOBID -n$K -c$((F*T)) --cpu-bind=cores --overlap bash -c \
    "$PY -u $DRV $SIM --models halo nla --baryons 0 1 --rots 0 1 2 3 --worker \$((SLURM_PROCID % 16))/16 \
     --out $D/out_w\$SLURM_PROCID --scratch $D $STATARG > $D/w\$SLURM_PROCID.log 2>&1"
  t1=$(date +%s); kill $MEM
  echo "K=$K T=$T wall=$((t1-t0)) s tasks=$K" | tee $D/summary.txt
done
