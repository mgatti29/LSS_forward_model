#!/usr/bin/env bash
# One Slurm job = one node measuring every task (simulation x IA model x baryon draw x rotation) of the simulations in
# MANIFEST with K workers x T threads (run_measure.sh).  Resumable: finished (set, statistic) entries with the same
# configuration hash are skipped, so a resubmission continues.
#   STAGE reference:  calibration pass (--stats reference) of the near-fiducial simulations -> build_reference.py
#   STAGE production: the configured data vectors (DESY6, BFD, SGC, NGC; frozen products in config/reference/v1)
# usage: MEASURE_ENV=site/env.sh sbatch -N 1 --exclusive -t 1-00:00:00 [-p PARTITION] submit_measure.sh STAGE MANIFEST [K] [T]
#   outputs: $STATS_BASE/<STAGE>/<suite>/<run>/{stats|reference}_<model>_b<b>_r<r>.npz
#SBATCH -J dd_measure
#SBATCH -o logs/%x_%j.out
set -euo pipefail
stage="${1:?usage: submit_measure.sh reference|production MANIFEST [K] [T]}"
manifest="${2:?usage: submit_measure.sh reference|production MANIFEST [K] [T]}"
K="${3:-64}"; T="${4:-1}"
source "${MEASURE_ENV:?set MEASURE_ENV=/path/to/site/env.sh (see env_template.sh)}"
mapfile -t sims < "$manifest"
case "$stage" in
    reference)  extra=(--stats reference) ;;
    production) extra=() ;;
    *) echo "unknown stage $stage"; exit 2 ;;
esac
out="$STATS_BASE/$stage"
mkdir -p "$out" logs
echo "job ${SLURM_JOB_ID:-local} on ${SLURM_NODELIST:-$(hostname)}: $stage, ${#sims[@]} simulations, K=$K x T=$T"
echo "package $(git -C "$LFM" rev-parse HEAD) $(git -C "$LFM" status --porcelain | wc -l) local changes"
start=$(date +%s)
CPUS_PER_WORKER=$((CPUS_PER_WORKER_FACTOR*T)) bash "$MEASURE/run_measure.sh" "$K" "$T" "${sims[@]}" --out "$out" "${extra[@]}"
echo "done in $(( $(date +%s) - start )) s"
sacct -j "${SLURM_JOB_ID:-0}" --format=JobID,Elapsed,MaxRSS,TotalCPU,State 2>/dev/null || true
