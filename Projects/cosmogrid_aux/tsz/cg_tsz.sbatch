#!/bin/bash
# CosmoGrid campaign cg_aux_v1, tSZ STAGE (cg_tsz_v1): one Compton-y map (NSIDE 2048 float32) per cosmology whose
# generation is DONE, painted on the existing halo lightcone with the pinned CMBLensForge pressure painter.
# PREPARED, NOT SUBMITTED (awaiting audit and user go-ahead).
#
#   sbatch --array=0-<N-1> cg_tsz.sbatch [manifest]      (normally submitted by tsz/cg_tsz_cron.py)
#   every array task is identical: it claims work from ROOT/queue/tsz (production/cg_queue.py, read-only import),
#   gated on ROOT/queue/gen/done; resubmitting is idempotent, a preempted task loses at most its in-flight runs.
#   env: ROOT (default /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign), STREAMS (default 2), EST_MIN (default 12),
#        WALL (s, inside an allocation), WATCHDOG_MIN (default 10)
# Per stream: claim -> wipe ROOT/tsz_maps/<rel> of a previous attempt (incl. its .lc_tmp scratch) -> rebuild the z < 1.5
# halo lightcone (TSZ_LC_ZMAX, default 1.5; CosmoGrid tar read inside the CFS semaphore shared with generation, 24)
# -> paint (cg_tsz.py) -> map + tsz_meta.json
# (tmp + os.replace) -> cg_tsz_verify -> DONE (ROOT/queue/tsz/done/<key>.json).  Reads only the generation tree.
# STOP: ROOT/STOP (campaign) or ROOT/STOP_TSZ (this stage) stop claiming at run boundaries; immediate: scancel.
# Watchdog: a stream whose process tree gains no CPU time for WATCHDOG_MIN min is killed, its claim recorded as a
# failed attempt (cg_queue release-pid), and restarted (at most 3 abnormal exits); 2 consecutive failures in a
# stream -> the stream exits (circuit breaker).
#
#SBATCH -A m5099
#SBATCH -q overrun
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 02:00:00
#SBATCH -J cgaux_tsz
#SBATCH -x nid200002,nid200195
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/logs/%x_%A_%a.out
set -uo pipefail
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
MANIFEST=${1:-$HERE/production/manifests/cg_aux_v1_tier2500.txt}
ROOT=${ROOT:-/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign}
STREAMS=${STREAMS:-2}
EST_MIN=${EST_MIN:-12}
WATCHDOG_MIN=${WATCHDOG_MIN:-10}
T0=$(date +%s)
DEADLINE=$(( T0 + ${WALL:-7200} - 180 ))
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 CG_ROOT=$ROOT
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
JOB=${CG_TAG:-${SLURM_JOB_ID:-x}}
LOGS=$ROOT/logs/tsz
mkdir -p $LOGS $ROOT/tsz_maps
[ -f $ROOT/STOP ] && { echo "campaign STOP present"; exit 0; }
[ -f $ROOT/STOP_TSZ ] && { echo "STOP_TSZ present"; exit 0; }
$PY $HERE/production/cg_queue.py reap $ROOT tsz
( while true; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; sleep 30; done ) \
    > $LOGS/mem_${JOB}.txt 2>/dev/null &
MEMPID=$!

run_stream() {                                       # $1 = stream name
  local s=$1 n=0
  while true; do
    local left=$(( DEADLINE - $(date +%s) ))
    [ $left -lt 900 ] && break
    [ $n -ge 3 ] && { echo "$(date '+%F %T') stream $s: 3 abnormal exits, giving up" >> $LOGS/watchdog.log; break; }
    [ -f $ROOT/STOP ] || [ -f $ROOT/STOP_TSZ ] && break
    $PY $HERE/production/cg_queue.py has-work $ROOT tsz $MANIFEST --require-done gen || { echo "stream $s: no claimable work"; break; }
    setsid env OMP_NUM_THREADS=1 $PY -u $HERE/tsz/cg_tsz.py queue --root $ROOT --manifest $MANIFEST \
        --deadline $DEADLINE --stream ${JOB}_$s --est-min $EST_MIN --nproc 64 \
        >> $LOGS/tsz_${JOB}_$s.log 2>&1 &
    local pid=$! last=-1 still=0 killed=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local cpu=$(ps -o times= --sid $pid 2>/dev/null | awk '{t+=$1} END{print t+0}')
      if [ "$cpu" = "$last" ]; then still=$((still + 1)); else still=0; last=$cpu; fi
      # waiting for a slot of the campaign-wide CFS semaphore (heartbeat touched by cg_queue.Slots) is not a hang
      hb=$ROOT/locks/waiting/$(hostname)_$pid
      if [ -f $hb ] && [ $(( $(date +%s) - $(stat -c %Y $hb) )) -lt 120 ]; then still=0; fi
      if [ $still -ge $WATCHDOG_MIN ]; then
        echo "$(date '+%F %T') watchdog: tsz stream $s pid $pid no CPU progress for $WATCHDOG_MIN min, killing" \
            | tee -a $LOGS/watchdog.log
        kill -9 -- -$pid 2>/dev/null
        killed=1
        break
      fi
    done
    wait $pid 2>/dev/null
    local rc=$?
    $PY $HERE/production/cg_queue.py release-pid $ROOT tsz $pid \
        "tsz stream $s exited rc=$rc killed_by_watchdog=$killed (job $JOB)" >> $LOGS/tsz_${JOB}_$s.log 2>&1
    n=$((n + 1))
    [ $killed -eq 1 ] || [ $rc -ne 0 ] || break
  done
}
for s in $(seq 0 $((STREAMS - 1))); do
  run_stream s$s &
  sleep 15
done
wait $(jobs -p | grep -v "^$MEMPID$") 2>/dev/null
kill $MEMPID 2>/dev/null
MINAVAIL=$(awk 'NR==1||$2<m{m=$2} END{print m}' $LOGS/mem_${JOB}.txt)
echo "job $JOB task ${SLURM_ARRAY_TASK_ID:-x}: wall $(( $(date +%s) - T0 )) s, min MemAvailable $((MINAVAIL/1048576)) GB"
