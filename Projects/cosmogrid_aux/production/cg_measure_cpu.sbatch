#!/bin/bash
# CosmoGrid auxiliary campaign cg_aux_v1, STAGE 2a (CPU statistics) through QOS overrun (m5099; user approval
# 2026-12-20).  Same restartable design as cg_generate.sbatch:
#   loop until < 25 min remain: claim BATCH runs whose generation is DONE (queue/gen/done) and whose CPU statistics
#   are not (queue/cpu), wipe their stats directories (partial files of a previous attempt), run the frozen
#   production measure_mocks.py (config v1: moments, peaks, minkowski, pdf, cumulants, minkowski_corrected;
#   4 samples x 4 rotations) with 16 workers x 8 threads, then cg_stats_finish.py: DONE only if all workers exited 0
#   and cg_verify_stats.py passes (all finite, frozen config_hash).  Never deletes mocks.
#   sbatch --array=0-<N-1>%<concurrency> cg_measure_cpu.sbatch [manifest]
#   env: ROOT, BATCH (runs per measurement round, default 8 = 32 (run, rotation) units on 16 workers, ~10 min)
#
#SBATCH -A m5099
#SBATCH -q overrun
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 02:00:00
#SBATCH -J cgaux_mcpu
#SBATCH -x nid200002,nid200195
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/logs/%x_%A_%a.out
set -uo pipefail
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
MANIFEST=${1:-$HERE/production/manifests/cg_aux_v1_tier2500.txt}
ROOT=${ROOT:-/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign}
BATCH=${BATCH:-8}
T0=$(date +%s)
DEADLINE=$(( T0 + ${WALL:-7200} - 1500 ))
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CLAIM_PID=$$
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
LFM=/pscratch/sd/m/mgatti/lfm_sc_lpor_batched
JOB=${CG_TAG:-${SLURM_JOB_ID:-x}}
mkdir -p $ROOT/logs $ROOT/stats_cpu $ROOT/scratch_measure
$PY $HERE/production/cg_queue.py reap $ROOT cpu
ROUND=0
while [ $(date +%s) -lt $DEADLINE ]; do
  mapfile -t RUNS < <($PY $HERE/production/cg_queue.py claim-batch $ROOT cpu $BATCH $MANIFEST --require-done gen)
  [ ${#RUNS[@]} -eq 0 ] && { echo "nothing to measure"; break; }
  SIMS=()
  for r in "${RUNS[@]}"; do
    rel=${r#*/raw/}
    sd=$ROOT/stats_cpu/$(basename $(dirname $rel))/$(basename $rel)
    rm -f $sd/*.npz
    SIMS+=("$ROOT/mocks/$rel")
  done
  T1=$(date +%s)
  PIDS=()
  for w in $(seq 0 15); do
    PYTHONPATH=$LFM OMP_NUM_THREADS=8 $PY -u $LFM/Projects/des_decade_run/measure/measure_mocks.py "${SIMS[@]}" \
        --models noia --baryons 0 --rots 0 1 2 3 --out $ROOT/stats_cpu --scratch $ROOT/scratch_measure \
        --worker $w/16 > $ROOT/logs/mcpu_${JOB}_r${ROUND}_$w.log 2>&1 &
    PIDS+=($!)
  done
  OK=1
  for p in "${PIDS[@]}"; do wait $p || OK=0; done
  echo "round $ROUND: ${#SIMS[@]} runs in $(( $(date +%s) - T1 )) s, workers_ok=$OK"
  $PY $HERE/production/cg_stats_finish.py $ROOT $OK "${RUNS[@]}"
  ROUND=$((ROUND + 1))
done
echo "job $JOB: wall $(( $(date +%s) - T0 )) s, $ROUND rounds"
