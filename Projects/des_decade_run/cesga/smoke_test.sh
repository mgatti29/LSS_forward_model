#!/usr/bin/env bash
# CESGA FinisTerrae III: single-simulation smoke test.
# Exercises FoF extraction, halo lightcone, one baryon draw, one rotation.
# Output goes to a scratch directory on LUSTRE, not the simulation.
#
# usage: sbatch smoke_test.sh SUITE RUN_DIR
#   SUITE:   simulation suite (e.g. A)
#   RUN_DIR: full path to the simulation directory
#
#SBATCH -A cscot
#SBATCH -J dd_smoke
#SBATCH -p short
#SBATCH -q short
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail

suite="${1:?usage: smoke_test.sh SUITE RUN_DIR}"
sim="${2:?usage: smoke_test.sh SUITE RUN_DIR}"

STORE="${STORE:?STORE env var not set}"
LUSTRE="${LUSTRE:?LUSTRE env var not set}"

LFM="${LFM:-$HOME/research/LSS_forward_model}"
FOF_ROOT="${FOF_ROOT:?set FOF_ROOT to the FoF catalogue directory}"
OUT="${OUT:-$LUSTRE/des_decade_smoke/$(basename "$sim")}"
export DES_DECADE_INPUTS="${DES_DECADE_INPUTS:-$LUSTRE/des_decade_run_inputs}"

source "$LFM/Projects/des_decade_run/cesga/env.sh"

cd "$LFM/Projects/des_decade_run"
mkdir -p "$OUT" cesga/logs

extra=()
[[ -d "$sim/fof" ]] || extra+=(--fof-tar "$FOF_ROOT/$(basename "$sim").fof.tar.gz")

start=$(date +%s)
python -u make_mocks.py "$sim" --out "$OUT" --sim-id "smoke/runs${suite}/$(basename "$sim")" \
    --models halo --baryons 0 --rots 0 --nproc "$SLURM_CPUS_PER_TASK" "${extra[@]}"
echo "wall $(( $(date +%s) - start )) s"
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State
