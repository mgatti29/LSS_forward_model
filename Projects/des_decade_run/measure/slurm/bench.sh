#!/usr/bin/env bash
# Node benchmark of the production measurement (any Slurm site; site settings in MEASURE_ENV) (one simulation = 16 tasks per worker group).
# usage: MEASURE_ENV=site/env.sh sbatch -N 1 --exclusive -t 12:00:00 [-p PARTITION] bench.sh SIM_DIR ["64:1 32:2 16:4"]
#   then: python $MEASURE/tests/bench_summary.py $STATS_BASE/bench_<jobid> 64
#   Needs the frozen products (config/reference/v1); before they exist use STATS="moments minkowski cumulants".
#SBATCH -J dd_measure_bench
#SBATCH -o logs/%x_%j.out
set -eu
sim="${1:?usage: bench.sh SIM_DIR [K:T ...]}"
configs="${2:-64:1 32:2 16:4}"
source "${MEASURE_ENV:?set MEASURE_ENV=/path/to/site/env.sh (see env_template.sh)}"
mkdir -p logs
STATS=${STATS:-} bash "$MEASURE/tests/bench_node.sh" "$SLURM_JOB_ID" "$sim" "$STATS_BASE/bench_$SLURM_JOB_ID" "$configs"
