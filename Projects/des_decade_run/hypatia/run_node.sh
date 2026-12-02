#!/usr/bin/env bash
# One Slurm job = one node = one driver process running ONE stage for the simulations of a manifest, WORKERS at a
# time (forked; the mocks stage loads the survey catalogues once and shares them copy-on-write).  The campaign runs
# the stages as separate passes (prep, then baryons, then mocks), so the memory peaks of different stages never
# coincide on a node.  Extracted tarball members and, after the mocks, the IA halo lightcone are deleted
# (--cleanup).  Finished stages (STAGE_done.json) are skipped, so resubmitting resumes.
#
# usage: STAGE=prep|baryons|mocks sbatch -p CORES40 --exclusive -c 40 --mem=0 run_node.sh SUITE MANIFEST
#   env: WORKERS, NPROC (processes per simulation), MOCK_PROCS, MODELS (default "halo nla"), LFM, TAR_ROOT
# Defaults per stage: 40-core / 322 GB node benchmark, 2026-12-01 (runsW run008/run009 from the tarballs):
#   prep     3 x 13   ~1350 s for 3 simulations, I/O bound (FoF tarball 82 GB per simulation)
#   baryons  2 x 20   ~3200 s for 2 (lightcone extraction, both draws, kappa_CMB); node peak 298 GB -- 3 run out
#   mocks    2 x 20, MOCK_PROCS 4   ~13500 s for 2 (2 draws x 4 rotations, halo IA + NLA); node peak 256 GB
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
case "$STAGE" in
    prep)    WORKERS=${WORKERS:-3} ;;
    baryons) WORKERS=${WORKERS:-2} ;;
    mocks)   WORKERS=${WORKERS:-2}; MOCK_PROCS=${MOCK_PROCS:-4} ;;
    *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
NPROC=${NPROC:-$(( CPUS / WORKERS ))}
MOCK_PROCS=${MOCK_PROCS:-1}
MODELS=${MODELS:-halo nla}
TAR_ROOT=${TAR_ROOT:-/share/gowerst/ucapwhi/GowerStreetExtendedSims/runs${suite}}
source "${LFM:-/share/lustre/mgatti/LSS_forward_model}/Projects/des_decade_run/hypatia/env.sh"   # not dirname $0: sbatch runs a spool copy

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $(wc -l < "$manifest") simulations, stage $STAGE, $WORKERS workers" \
     "x $NPROC processes, mock procs $MOCK_PROCS, models $MODELS"
echo "package $(git -C "$LFM" rev-parse HEAD) ($(git -C "$LFM" rev-parse --abbrev-ref HEAD))"
start=$(date +%s)
"$PY" -u "$LFM/Projects/des_decade_run/make_mocks.py" --manifest "$manifest" --workers "$WORKERS" --nproc "$NPROC" \
    --mock-procs "$MOCK_PROCS" --stage "$STAGE" --models $MODELS --tar-root "$TAR_ROOT" --cleanup
echo "wall $(( $(date +%s) - start )) s"
[[ -n "${SLURM_JOB_ID:-}" ]] && sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State || true
