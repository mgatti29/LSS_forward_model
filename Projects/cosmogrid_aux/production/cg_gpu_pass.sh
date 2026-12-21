#!/bin/bash
# STAGE 2b, GPU pass of the cg_aux_v1 campaign (PREPARED, NOT LAUNCHED: GPU not committed until the i3PCF profiling).
# Same claim/DONE design as stages 1 and 2a (production/cg_queue.py, stage 'gpu'): claims N_SIMS runs whose CPU
# statistics are DONE (queue/cpu/done) and whose GPU statistics are not, runs the frozen production measure_gpu.py
# (dST complex refine 4, then i3PCF; 4 rotations each) on 4 GPUs, then cg_gpu_finish.py: DONE (and deletion of that
# run's 16 mock files) only if all workers exited 0 and BOTH CPU and GPU statistics verify (all finite, frozen
# config_hash); otherwise a failed attempt with the mocks kept.  Claims of a preempted/cancelled job are released by
# the reaper at the next start; concurrent passes never take the same run.
#
#   sbatch -A des_g -q regular -C "gpu&hbm80g" -N 1 --exclusive --mem=0 -t 02:00:00 -J cgaux_gpu cg_gpu_pass.sh [manifest]
#   env: ROOT (default /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign), N_SIMS (default 16; 32-64 amortises the
#        ~1050 s of serialised geometry loads), DST_ROTS, I3PCF_ROTS, I3PCF_GROUPS (all|prod), I3PCF_PREFETCH, I3PCF_PREP_THREADS
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/logs/%x_%j.out
set -uo pipefail
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
MANIFEST=${1:-$HERE/production/manifests/cg_aux_v1_tier2500.txt}
ROOT=${ROOT:-/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign}
N_SIMS=${N_SIMS:-16}
I3PCF_ROTS=${I3PCF_ROTS:-0 1 2 3}
DST_ROTS=${DST_ROTS:-0 1 2 3}
# i3PCF through the CosmoGrid wrapper (reports/i3pcf_profiling/I3PCF_FAST_NOTE.md): all scales in one geometry group
# (needs 80 GB GPUs: hbm80g), prefetch 6 x 4 threads; outputs bit-identical to the production command (benchmark
# 63556338).  I3PCF_GROUPS=prod restores the production layout (e.g. on 40 GB GPUs).
I3PCF_GROUPS=${I3PCF_GROUPS:-all}
I3PCF_PREFETCH=${I3PCF_PREFETCH:-6}
I3PCF_PREP_THREADS=${I3PCF_PREP_THREADS:-4}
export LFM=/pscratch/sd/m/mgatti/lfm_sc_lpor_batched MOCKS_BASE=x STATS_BASE=x
source $LFM/Projects/des_decade_run/measure/slurm/env_gpu_nersc.sh          # sets PYTHON, MEASURE, JAX/CUDA env
CPY="env PYTHONNOUSERSITE=1 CLAIM_PID=$$ /global/cfs/cdirs/m5099/env/pyccl_env/bin/python"
mkdir -p $ROOT/logs $ROOT/stats_gpu
$CPY $HERE/production/cg_queue.py reap $ROOT gpu
mapfile -t RUNS < <($CPY $HERE/production/cg_queue.py claim-batch $ROOT gpu $N_SIMS $MANIFEST --require-done cpu)
[ ${#RUNS[@]} -eq 0 ] && { echo "nothing to measure on GPU"; exit 0; }
SIMS=()
for r in "${RUNS[@]}"; do
  rel=${r#*/raw/}
  rm -f $ROOT/stats_gpu/$(basename $(dirname $rel))/$(basename $rel)/*.npz     # partial files of a previous attempt
  SIMS+=("$ROOT/mocks/$rel")
done
TAG=${SLURM_JOB_ID:-x}_$(date +%H%M%S)
cd $MEASURE
T0=$(date +%s)
OK=1
PIDS=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g $PYTHON -u measure_gpu.py "${SIMS[@]}" --models noia --baryons 0 --rots $DST_ROTS --stats dst \
      --out $ROOT/stats_gpu --worker $g/4 --prefetch 2 --prep-threads 8 > $ROOT/logs/gpu_dst_${TAG}_$g.log 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p || OK=0; done
T1=$(date +%s)
# GPU-memory guard: the merged group peaks at 77129 MiB (NGC, benchmark 63556338); fall back to the production grouping
# unless every GPU has I3PCF_MERGED_NEED_MIB free, and record per-GPU memory during the phase
if [ "$I3PCF_GROUPS" = all ]; then
  MINFREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -1)
  if [ -z "$MINFREE" ] || [ "$MINFREE" -lt "${I3PCF_MERGED_NEED_MIB:-79000}" ]; then
    echo "GPU guard: min free GPU memory ${MINFREE:-unknown} MiB < ${I3PCF_MERGED_NEED_MIB:-79000}: production grouping"
    I3PCF_GROUPS=prod
  fi
fi
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 10; done ) \
    > $ROOT/logs/gpu_mem_${TAG}.txt 2>/dev/null &
GMON=$!
PIDS=()
for g in 0 1 2 3; do
  CG_I3PCF_GROUPS=$I3PCF_GROUPS CUDA_VISIBLE_DEVICES=$g $PYTHON -u $HERE/production/cg_i3pcf_fast.py "${SIMS[@]}" \
      --models noia --baryons 0 --rots $I3PCF_ROTS --stats i3pcf --out $ROOT/stats_gpu --worker $g/4 \
      --prefetch $I3PCF_PREFETCH --prep-threads $I3PCF_PREP_THREADS > $ROOT/logs/gpu_i3pcf_${TAG}_$g.log 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p || OK=0; done
T2=$(date +%s)
kill $GMON 2>/dev/null
echo "i3PCF groups $I3PCF_GROUPS; per-GPU peak used MiB: $(awk '{for(i=2;i<=NF;i++) if($i>m[i]) m[i]=$i} END{for(i=2;i<=5;i++) printf "%s ", m[i]}' $ROOT/logs/gpu_mem_${TAG}.txt)"
echo "GPU pass ${#SIMS[@]} runs: dst $((T1 - T0)) s (rots $DST_ROTS), i3pcf $((T2 - T1)) s (rots $I3PCF_ROTS), workers_ok=$OK"
$CPY $HERE/production/cg_gpu_finish.py $ROOT $OK "${RUNS[@]}"
