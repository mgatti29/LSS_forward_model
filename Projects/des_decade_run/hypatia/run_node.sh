#!/usr/bin/env bash
# One Slurm job = one node = one driver process running ONE stage for the simulations of a manifest, WORKERS at a
# time (forked; the mocks stage loads the survey catalogues once and shares them copy-on-write).  The campaign runs
# the stages as separate passes (prep, then baryons, then mocks), so the memory peaks of different stages never
# coincide on a node.  Extracted tarball members and, after the mocks, the IA halo lightcone are deleted
# (--cleanup).  Finished stages (STAGE_done.json) are skipped, so resubmitting resumes.
#
# usage: STAGE=prep|baryons|mocks sbatch -p PART --exclusive -c CORES --mem=0 run_node.sh SUITE MANIFEST
#   env: CTL (set by campaign_ctl.py: run a controller pass at the end), CLASS (lcdm | wcdm | w0wacdm, sets the workers), WORKERS, NPROC (processes per simulation), MOCK_PROCS, MODELS (default auto: halo + NLA for LCDM, halo only otherwise), SAVE_EXTRA
#        ("noiseless noise" for validation subsets), FLOAT32 (default "outputs fields numerators"), STALL_S, LFM, TAR_ROOT,
#        SC_PRESCRIPTION (default historical: the campaign started before 2026-12-18; production = lpor_v2 + DECADE C0.3,
#        only with OUT_ROOT), OUT_ROOT (outputs in OUT_ROOT/runs<SUITE>/<run> instead of the simulation directories),
#        CAMPAIGN_CONF (the controller configuration of the end-of-job pass; default campaign.conf)
# Workers per partition, stage and class: node_settings.sh (read at job start from $LFM).
#SBATCH -J dd_node
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
# These jobs take whole nodes and never set -c: a SLURM_CPUS_PER_TASK or thread count in the environment was inherited
# from the job that submitted this one (--export=ALL from the 1-core heartbeat), and gave 1 process / 1 thread per
# simulation (2026-12-03/04).  Cores come from the node.
unset SLURM_CPUS_PER_TASK OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_MAX_THREADS
suite="${1:?usage: run_node.sh SUITE MANIFEST}"
manifest="${2:?usage: run_node.sh SUITE MANIFEST}"
STAGE=${STAGE:?STAGE=prep|baryons|tsz|mocks}
PART=${SLURM_JOB_PARTITION:-CORES40}
CLASS=${CLASS:-lcdm}                 # cosmology class of the manifest (campaign.sh: its directory name)
LFM=${LFM:-/share/lustre/mgatti/LSS_forward_model}
source "$LFM/Projects/des_decade_run/hypatia/node_settings.sh"
w=$(workers_for "$PART" "$STAGE" "$CLASS")
case "$STAGE" in prep|baryons|tsz|mocks) ;; *) echo "unknown STAGE $STAGE"; exit 1 ;; esac
# kappa_CMB (coshirex.py) imports ducc0, whose conda-forge build in lss_py is the x86-64-v4 (AVX-512) variant: on
# SMP compute-0-12 (Xeon E7 v2, no AVX2/AVX-512) the import dies with SIGILL.  Every other node has AVX-512.
if [[ $STAGE == baryons ]] && ! grep -q -m1 avx512f /proc/cpuinfo; then
    echo "$(hostname) has no AVX-512: ducc0 (x86-64-v4 build) dies with an illegal instruction; run the baryons stage elsewhere"; exit 2
fi
WORKERS=${WORKERS:-$w}
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
NPROC=${NPROC:-$(( CPUS / WORKERS ))}
MOCK_PROCS=${MOCK_PROCS:-$([[ $PART == SMP ]] && echo 2 || echo 4)}
MODELS=${MODELS:-auto}              # auto: halo + NLA for LCDM simulations, halo only for wCDM / w0waCDM
FLOAT32=${FLOAT32:-outputs fields numerators}
STALL_S=${STALL_S:-7200}            # no log output for this long: a forked worker was killed, end the job
TAR_ROOT=${TAR_ROOT:-/share/gowerst/ucapwhi/GowerStreetExtendedSims/runs${suite}}
SC_PRESCRIPTION=${SC_PRESCRIPTION:-historical}   # explicit: make_mocks.py defaults to production since 2026-12-18
OUT_ROOT=${OUT_ROOT:-}
CAMPAIGN_CONF=${CAMPAIGN_CONF:-campaign.conf}
if [[ $SC_PRESCRIPTION != historical && -z $OUT_ROOT ]]; then
    echo "SC_PRESCRIPTION=$SC_PRESCRIPTION needs OUT_ROOT: the simulation directories hold historical mocks"; exit 1
fi
source "$LFM/Projects/des_decade_run/hypatia/env.sh"   # not dirname $0: sbatch runs a spool copy

echo "job ${SLURM_JOB_ID:-local} on $(hostname) ($PART): $(wc -l < "$manifest") simulations, stage $STAGE," \
     "$WORKERS workers x $NPROC processes, mock procs $MOCK_PROCS, models $MODELS, float32 $FLOAT32," \
     "save extra ${SAVE_EXTRA:-none}, SC prescription $SC_PRESCRIPTION, output ${OUT_ROOT:-simulation directories}"
echo "package $(git -C "$LFM" rev-parse HEAD) ($(git -C "$LFM" rev-parse --abbrev-ref HEAD))"
log=$(mktemp -p "${TMPDIR:-/tmp}" run_node.XXXX.log)
start=$(date +%s)
FOF_CONCURRENCY=${FOF_CONCURRENCY:-0}
_fof_conc=""
(( FOF_CONCURRENCY > 0 )) && _fof_conc="--fof-concurrency $FOF_CONCURRENCY"
setsid "$PY" -u "$LFM/Projects/des_decade_run/make_mocks.py" --manifest "$manifest" --workers "$WORKERS" --nproc "$NPROC" \
    --mock-procs "$MOCK_PROCS" --stage "$STAGE" --models $MODELS --tar-root "$TAR_ROOT" --cleanup \
    --float32 $FLOAT32 --save-extra ${SAVE_EXTRA:-} --sc-prescription "$SC_PRESCRIPTION" ${OUT_ROOT:+--out-root "$OUT_ROOT"} \
    ${_fof_conc:-} \
    > >(tee "$log") 2>&1 &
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
if [[ -n "${CTL:-}" ]]; then        # jobs submitted by campaign_ctl.py: a pass of the controller (retries, new chunks)
    name=$(basename "$CAMPAIGN_CONF" .conf); name=${name#campaign}       # campaign.conf -> logs/ctl.log
    ( cd "$LFM/Projects/des_decade_run/hypatia" && timeout 1800 /usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" \
        --submit --quiet >> "logs/ctl$name.log" 2>&1 ) || echo "controller pass failed (see logs/ctl$name.log)"
    ( cd "$LFM/Projects/des_decade_run/hypatia"        # re-seed the heartbeat if none is queued or running
      man=$(/usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --get MANIFESTS)
      hb=$(/usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --get HEARTBEAT)
      [[ ! -e $man/STOP_HEARTBEAT && -z $(squeue -h -u "$USER" -n "$hb" -o %i) ]] \
          && sbatch --parsable -J "$hb" -o "logs/$hb.out" --export=ALL,HERE="$PWD",CAMPAIGN_CONF="$CAMPAIGN_CONF" \
             ctl_heartbeat.sh | sed 's/^/heartbeat re-seeded: /' ) || true
fi
exit $rc
