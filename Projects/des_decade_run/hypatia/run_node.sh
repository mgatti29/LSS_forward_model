#!/usr/bin/env bash
# One Slurm job = one node = one driver process running ONE stage for the simulations of a manifest, WORKERS at a
# time (forked; the mocks stage loads the survey catalogues once and shares them copy-on-write).  The campaign runs
# the stages as separate passes (prep, then baryons, then mocks), so the memory peaks of different stages never
# coincide on a node.  Extracted tarball members and, after the mocks, the IA halo lightcone are deleted
# (--cleanup).  Finished stages (STAGE_done.json) are skipped, so resubmitting resumes.
#
# usage: STAGE=prep|baryons|mocks sbatch -p PART --exclusive -c CORES --mem=0 run_node.sh SUITE MANIFEST
#   env: WORKERS, NPROC (processes per simulation), MOCK_PROCS, MODELS (default auto: halo + NLA for LCDM, halo only otherwise), SAVE_EXTRA
#        ("noiseless noise" for validation subsets), FLOAT32 (default "outputs fields numerators"), STALL_S, LFM, TAR_ROOT
# Workers per stage and partition (node memory bounds them; no memory cgroup on Hypatia, so an over-subscribed
# node loses a forked worker to the OOM killer and the simulation stalls -> watchdog below).  Measured 2026-12-01/02
# (halo + NLA, float32 fields and numerators, which save ~29 GB per simulation with differences < 1e-6 sigma):
#   CORES40 (40 c, 315 GB) and RCIF (40 c, 376 GB): prep 3, baryons 2 (peak 298 GB), mocks 3 x MOCK_PROCS 4 (246 GB)
#   CORES64 (64 c, 503 GB): prep 4, baryons 3 (peak 388 GB), mocks 5 x MOCK_PROCS 4 (360 GB; 2,657 s per simulation)
#   SMP (1.5 TB; compute-0-12: 60 c Xeon E7-4890 v2 without AVX2, prep and mocks only; compute-0-13: 80 c Gold 6138):
#     prep 5, baryons 5 (peak 699 GB), mocks 10 x MOCK_PROCS 2 (under test)
#SBATCH -J dd_node
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
suite="${1:?usage: run_node.sh SUITE MANIFEST}"
manifest="${2:?usage: run_node.sh SUITE MANIFEST}"
STAGE=${STAGE:?STAGE=prep|baryons|mocks}
PART=${SLURM_JOB_PARTITION:-CORES40}
case "$PART:$STAGE" in
    CORES64:prep) w=4 ;;  CORES64:baryons) w=3 ;;  CORES64:mocks) w=5 ;;
    SMP:prep)     w=5 ;;  SMP:baryons)     w=5 ;;  SMP:mocks)     w=10 ;;
    *:prep)       w=3 ;;  *:baryons)       w=2 ;;  *:mocks)       w=3 ;;
esac
case "$STAGE" in prep|baryons|mocks) ;; *) echo "unknown STAGE $STAGE"; exit 1 ;; esac
if [[ $STAGE == baryons ]] && ! grep -q -m1 avx2 /proc/cpuinfo; then   # SMP compute-0-12 (Xeon E7 v2): ducc0 (kappa_CMB)
    echo "$(hostname) has no AVX2: ducc0 dies with an illegal instruction; run the baryons stage elsewhere"; exit 2
fi
WORKERS=${WORKERS:-$w}
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
NPROC=${NPROC:-$(( CPUS / WORKERS ))}
MOCK_PROCS=${MOCK_PROCS:-$([[ $PART == SMP ]] && echo 2 || echo 4)}
MODELS=${MODELS:-auto}              # auto: halo + NLA for LCDM simulations, halo only for wCDM / w0waCDM
FLOAT32=${FLOAT32:-outputs fields numerators}
STALL_S=${STALL_S:-7200}            # no log output for this long: a forked worker was killed, end the job
TAR_ROOT=${TAR_ROOT:-/share/gowerst/ucapwhi/GowerStreetExtendedSims/runs${suite}}
source "${LFM:-/share/lustre/mgatti/LSS_forward_model}/Projects/des_decade_run/hypatia/env.sh"   # not dirname $0: sbatch runs a spool copy

echo "job ${SLURM_JOB_ID:-local} on $(hostname) ($PART): $(wc -l < "$manifest") simulations, stage $STAGE," \
     "$WORKERS workers x $NPROC processes, mock procs $MOCK_PROCS, models $MODELS, float32 $FLOAT32," \
     "save extra ${SAVE_EXTRA:-none}"
echo "package $(git -C "$LFM" rev-parse HEAD) ($(git -C "$LFM" rev-parse --abbrev-ref HEAD))"
log=$(mktemp -p "${TMPDIR:-/tmp}" run_node.XXXX.log)
start=$(date +%s)
setsid "$PY" -u "$LFM/Projects/des_decade_run/make_mocks.py" --manifest "$manifest" --workers "$WORKERS" --nproc "$NPROC" \
    --mock-procs "$MOCK_PROCS" --stage "$STAGE" --models $MODELS --tar-root "$TAR_ROOT" --cleanup \
    --float32 $FLOAT32 --save-extra ${SAVE_EXTRA:-} > >(tee "$log") 2>&1 &
pid=$!                              # session leader: kill -- -$pid reaches the forked workers and their pools
while kill -0 $pid 2>/dev/null; do
    sleep 300
    if (( $(date +%s) - $(stat -c %Y "$log") > STALL_S )); then
        echo "WATCHDOG: no output for ${STALL_S} s (a worker was probably killed); stopping. Resubmit to resume."
        kill -TERM -- -$pid || true; sleep 60; kill -KILL -- -$pid 2>/dev/null || true
        break
    fi
done
wait $pid && rc=0 || rc=$?
rm -f "$log"
echo "wall $(( $(date +%s) - start )) s, exit $rc"
[[ -n "${SLURM_JOB_ID:-}" ]] && sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State || true
exit $rc
