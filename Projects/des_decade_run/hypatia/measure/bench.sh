#!/usr/bin/env bash
# Node benchmark of the production measurement on Hypatia (one simulation = 16 tasks per worker group).
# usage: sbatch -p CORES64 -N 1 --exclusive --mem=0 -t 12:00:00 bench.sh SIM_DIR ["64:1 32:2 16:4"]
#   then: python $MEASURE/tests/bench_summary.py $STATS_BASE/bench_<jobid> 64
#   Needs the frozen products (config/reference/v1); before they exist use STATS="moments minkowski cumulants".
#SBATCH -J dd_measure_bench
#SBATCH -o logs/%x_%j.out
set -eu
sim="${1:?usage: bench.sh SIM_DIR [K:T ...]}"
configs="${2:-64:1 32:2 16:4}"
source "$(dirname "$0")/env.sh"
mkdir -p logs
STATS=${STATS:-} bash "$MEASURE/tests/bench_node.sh" "$SLURM_JOB_ID" "$sim" "$STATS_BASE/bench_$SLURM_JOB_ID" "$configs"
