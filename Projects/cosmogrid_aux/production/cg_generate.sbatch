#!/bin/bash
# CosmoGrid auxiliary campaign cg_aux_v1, STAGE 1 (generation) through QOS overrun (user approval 2026-12-20:
# account m5099, CPU allocation exhausted -> overrun; overrides the usual -A des rule for this campaign only).
#
#   sbatch --array=0-<N-1>%<concurrency> cg_generate.sbatch [manifest]
#   every array task is identical: it claims work from the file-system queue (production/cg_queue.py), so
#   resubmitting the same array is idempotent and a preempted/timed-out task loses at most its in-flight runs.
#   env: ROOT (default /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign), STREAMS (default 2), EST_MIN (initial per-run
#        duration estimate, default 40; replaced by the median of verified runs once >= 3 exist)
#
# Per node: STREAMS independent driver processes (cg_make_mocks.py --queue-root), each: imports + sample loading
# (production inputs read from the byte-identical pscratch staging, DES_DECADE_INPUTS), then a loop: claim one run
# (os.mkdir lock) only if 1.15 x estimate + 3 min fits before the deadline, wipe the run directory, generate
# (density, FoF -> halo lightcone, ONE baryon draw from the production prior shared by the 4 rotations, delta_b,
# kappa_CMB dmo + b0, 16 mocks; all products written tmp + os.replace), verify content (production/cg_verify_gen.py:
# shapes, dtypes, finite values, prior range, mocks carrying the draw), and only then mark DONE (queue/gen/done/<key>.json
# with sizes and timings).  Nothing is deleted except the partial outputs of a claimed run's previous attempt.
# Watchdog: a stream whose process tree accumulates no CPU time for WATCHDOG_MIN (default 15) minutes (and is not
#   waiting for a CFS/input slot, heartbeat in ROOT/locks/waiting) is killed, its claim recorded as a failed attempt,
#   and the stream restarted if >= 60 min remain (at most 3 abnormal exits per stream).  A stream exits rc 0 (no
#   restart) on STOP, deadline, nothing claimable, backlog cap, or after 2 consecutive failed runs (circuit breaker).
# STOP (ROOT/STOP) pauses everything at run boundaries: no new claims, running runs finish.  Immediate: scancel.  Node memory is sampled every 30 s into logs/mem_<job>.txt.
# Configuration exactly as audited: production priors, one draw per cosmology, mass_cut 13.0 (default), no IA,
# kappa_CMB and delta_b kept, mocks kept (deleted only by cg_gpu_pass.sh after CPU + GPU verification).
# Permanent location of delta_b / kappa_CMB: pending user decision (NOT m5099 CFS); pscratch purge horizon ~8 weeks.
#
#SBATCH -A m5099
#SBATCH -q overrun
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 02:00:00
#SBATCH -J cgaux_gen
#SBATCH -x nid200002,nid200195
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/logs/%x_%A_%a.out
set -uo pipefail
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
MANIFEST=${1:-$HERE/production/manifests/cg_aux_v1_tier2500.txt}
ROOT=${ROOT:-/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign}
STREAMS=${STREAMS:-2}
EST_MIN=${EST_MIN:-25}
WATCHDOG_MIN=${WATCHDOG_MIN:-15}
T0=$(date +%s)
DEADLINE=$(( T0 + ${WALL:-7200} - 240 ))          # 2 h job (WALL s inside an allocation), 4 min for exit
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export DES_DECADE_INPUTS=$ROOT/inputs              # staged read-only copy of the production large inputs
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
JOB=${CG_TAG:-${SLURM_JOB_ID:-x}}
mkdir -p $ROOT/logs $ROOT/mocks $ROOT/scratch
[ -f $ROOT/inputs/sha256.txt ] || { echo "inputs not staged"; exit 2; }
cp -n $HERE/production/cg_aux_v1.json $ROOT/cg_aux_v1.json
$PY $HERE/production/cg_queue.py reap $ROOT gen
# node memory sampler
( while true; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; sleep 30; done ) \
    > $ROOT/logs/mem_${JOB}.txt 2>/dev/null &
MEMPID=$!

run_stream() {                                       # $1 = stream name; restarts after a watchdog kill
  local s=$1 n=0
  while true; do
    local left=$(( DEADLINE - $(date +%s) ))
    [ $left -lt 3600 ] && [ $n -gt 0 ] && break
    [ $n -ge 3 ] && { echo "$(date '+%F %T') stream $s: 3 abnormal exits, giving up" >> $ROOT/logs/watchdog.log; break; }
    # late start / STOP: no claimable work -> do not spend ~5 min loading inputs
    $PY $HERE/production/cg_queue.py has-work $ROOT gen $MANIFEST || { echo "stream $s: no claimable work or STOP"; break; }
    setsid env OMP_NUM_THREADS=1 $PY -u $HERE/cg_make_mocks.py --queue-root $ROOT --manifest $MANIFEST \
        --deadline $DEADLINE --stream ${JOB}_$s --est-min $EST_MIN --out-root $ROOT/mocks --scratch $ROOT/scratch \
        --keep-delta-b --kappa-cmb --nproc 64 --mock-procs 16 --lensing-threads 64 \
        >> $ROOT/logs/gen_${JOB}_$s.log 2>&1 &
    local pid=$! last=-1 still=0 killed=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local cpu=$(ps -o times= --sid $pid 2>/dev/null | awk '{t+=$1} END{print t+0}')
      if [ "$cpu" = "$last" ]; then still=$((still + 1)); else still=0; last=$cpu; fi
      # waiting for a CFS / input slot (heartbeat touched every poll by cg_queue.Slots) is not a hang
      hb=$ROOT/locks/waiting/$(hostname)_$pid
      if [ -f $hb ] && [ $(( $(date +%s) - $(stat -c %Y $hb) )) -lt 120 ]; then still=0; fi
      if [ $still -ge $WATCHDOG_MIN ]; then
        echo "$(date '+%F %T') watchdog: stream $s pid $pid no CPU progress for $WATCHDOG_MIN min, killing" \
            | tee -a $ROOT/logs/watchdog.log
        kill -9 -- -$pid 2>/dev/null
        killed=1
        break
      fi
    done
    wait $pid 2>/dev/null
    local rc=$?
    $PY $HERE/production/cg_queue.py release-pid $ROOT gen $pid \
        "stream $s exited rc=$rc killed_by_watchdog=$killed (job $JOB)" >> $ROOT/logs/gen_${JOB}_$s.log 2>&1
    n=$((n + 1))
    [ $killed -eq 1 ] || [ $rc -ne 0 ] || break      # rc 0: nothing claimable or deadline; else restart
  done
}
for s in $(seq 0 $((STREAMS - 1))); do
  run_stream s$s &
  sleep 20
done
wait $(jobs -p | grep -v "^$MEMPID$") 2>/dev/null
kill $MEMPID 2>/dev/null
MINAVAIL=$(awk 'NR==1||$2<m{m=$2} END{print m}' $ROOT/logs/mem_${JOB}.txt)
echo "job $JOB task ${SLURM_ARRAY_TASK_ID:-x}: wall $(( $(date +%s) - T0 )) s, min MemAvailable $((MINAVAIL/1048576)) GB"
