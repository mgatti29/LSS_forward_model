#!/bin/bash
# SUPERSEDED 2026-12-20 by the two-stage design (cg_generate.sbatch -> cg_measure_cpu.sbatch -> cg_gpu_pass.sh); kept for the pilot record.
# CosmoGrid auxiliary campaign cg_aux_v1 -- PREPARED, NOT LAUNCHED (requires explicit user approval).
#
#   sbatch --array=0-<ceil(N/RUNS_PER_NODE) - 1> cg_campaign.sbatch <manifest>
#   env: RUNS_PER_NODE (default 12), STREAMS (concurrent driver processes per node, default 2),
#        MEASURE_ON_THE_FLY (default 1), ROOT (output root, default /pscratch/sd/m/mgatti/cosmogrid_aux/cg_aux_v1)
#
# Threading (pilot-validated, 2026-12-20): every parent process is OpenMP single-threaded (OMP_NUM_THREADS=1).
# libgomp is not fork-safe and threadpoolctl is inert in pyccl_env (dl_iterate_phdr TypeError), so a parent that has
# used OpenMP deadlocks its forked workers (seen in the pilot).  OpenMP is used only inside the forked lensing-field
# child (cg_make_mocks.py --lensing-threads, which sets omp_set_num_threads in that child).
# Packing: STREAMS driver processes per node, each with its own share of the runs: per stream 64 baryonification /
# downgrade processes, 16 mock processes (all 16 (rotation, sample) mocks of a run in one pool, BFD first) and a
# 64-thread lensing child; ~63 GB driver + ~85 GB peak in children per stream (2 streams fit in 512 GB).
# After the mocks: production CPU statistics (measure_mocks.py, frozen config v1, 16 workers x 8 threads, OMP inside
# the measurement processes is safe: they fork nothing after OpenMP use).  production/cg_finalize.py then deletes the
# mocks of a run only if every measure worker exited 0 and cg_verify_stats.py finds all 4 rotations x 4 samples x 6
# statistics (config_hash + values); otherwise the mocks are kept and the run is listed in ROOT/incomplete_cpu.txt.
# KEEP_MOCKS=1 (needed for GPU statistics): verified runs are queued in ROOT/gpu_queue.txt and their mocks kept until
# production/cg_gpu_pass.sh has verified the CPU and GPU statistics.
#
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 08:00:00
#SBATCH -J cgaux_v1
#SBATCH -x nid200002,nid200195
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/logs/%x_%A_%a.out
set -uo pipefail
echo "cg_campaign.sbatch is SUPERSEDED (pilot record only; on-the-fly deletion, KEEP_MOCKS=0). Use cg_generate.sbatch / cg_measure_cpu.sbatch." >&2; exit 2
MANIFEST=${1:?manifest (production/manifests/cg_aux_v1_tier*.txt)}
RUNS_PER_NODE=${RUNS_PER_NODE:-12}
STREAMS=${STREAMS:-2}
MEASURE_ON_THE_FLY=${MEASURE_ON_THE_FLY:-1}
KEEP_MOCKS=${KEEP_MOCKS:-0}
ROOT=${ROOT:-/pscratch/sd/m/mgatti/cosmogrid_aux/cg_aux_v1}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
LFM=/pscratch/sd/m/mgatti/lfm_sc_lpor_batched
mkdir -p $ROOT/logs $ROOT/mocks $ROOT/stats_cpu
cp -n $HERE/production/cg_aux_v1.json $ROOT/cg_aux_v1.json
TASK=${SLURM_ARRAY_TASK_ID:-0}
i0=$(( TASK * RUNS_PER_NODE ))
mapfile -t RUNS < <(sed -n "$((i0 + 1)),$((i0 + RUNS_PER_NODE))p" "$MANIFEST")
[ ${#RUNS[@]} -eq 0 ] && exit 0
T0=$(date +%s)
# ---- mocks: STREAMS single-threaded drivers, runs dealt round-robin
for s in $(seq 0 $((STREAMS - 1))); do
  MY=()
  for k in "${!RUNS[@]}"; do [ $((k % STREAMS)) -eq $s ] && MY+=("${RUNS[$k]}"); done
  [ ${#MY[@]} -eq 0 ] && continue
  OMP_NUM_THREADS=1 /usr/bin/time -v $PY -u $HERE/cg_make_mocks.py "${MY[@]}" --out-root $ROOT/mocks \
      --nproc 64 --mock-procs 16 --lensing-threads 64 > $ROOT/logs/mocks_${SLURM_JOB_ID:-x}_${TASK}_s$s.log 2>&1 &
done
wait
T1=$(date +%s); echo "mocks wall $((T1 - T0)) s for ${#RUNS[@]} runs"
# ---- CPU statistics on the fly
if [ "$MEASURE_ON_THE_FLY" = "1" ]; then
  SIMS=()
  for r in "${RUNS[@]}"; do
    rel=${r#*/raw/}
    [ -f $ROOT/mocks/$rel/mocks_done.json ] && SIMS+=("$ROOT/mocks/$rel")
  done
  PIDS=()
  for w in $(seq 0 15); do
    PYTHONPATH=$LFM OMP_NUM_THREADS=8 $PY -u $LFM/Projects/des_decade_run/measure/measure_mocks.py "${SIMS[@]}" \
        --models noia --baryons 0 --rots 0 1 2 3 --out $ROOT/stats_cpu --scratch $ROOT/scratch_measure \
        --worker $w/16 > $ROOT/logs/measure_${SLURM_JOB_ID:-x}_${TASK}_$w.log 2>&1 &
    PIDS+=($!)
  done
  WORKERS_OK=1
  for p in "${PIDS[@]}"; do wait $p || WORKERS_OK=0; done
  T2=$(date +%s); echo "cpu stats wall $((T2 - T1)) s for ${#SIMS[@]} runs, workers_ok=$WORKERS_OK"
  # deletion only for verified-complete statistics (cg_verify_stats.py) and all workers exit 0; KEEP_MOCKS=1 queues
  # the run for the GPU pass (cg_gpu_pass.sh deletes after verifying CPU + GPU statistics)
  KEEP=""; [ "$KEEP_MOCKS" = "1" ] && KEEP="--keep-mocks"
  [ ${#SIMS[@]} -gt 0 ] && $PY $HERE/production/cg_finalize.py cpu $ROOT --sims "${SIMS[@]}" --workers-ok $WORKERS_OK $KEEP
fi
echo "total wall $(( $(date +%s) - T0 )) s"
