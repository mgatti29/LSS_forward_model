#!/bin/bash
# Run nbval_measure.py task lines with bounded concurrency (one process per line), on any cluster.
#   run_tasks.sh <tasks file> <concurrency>
# Environment: NBVAL_CONFIG (site config; default config/nersc.json), or NBVAL_SITE=hypatia -> config/hypatia.json.
# Python, workdir: from the config.  Logs: <workdir>/logs/<output stem>.log.  Existing outputs are skipped.
# Typical node use: concurrency x per-task --nproc ~ cores; the cb_recnu (CLASS) runs are CPU-bound in the
# neutrino reconstruction (~5-6 min per run at 8 concurrent tasks on a 256-thread node), TF runs are faster.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS="$(realpath "$1")"; NPAR="${2:-4}"
eval "$(python3 - "$HERE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import nbval_config as C
c = C.load()
print(f'PY="{c["python"]}"; WD="{c["workdir"]}"')
EOF
)"
mkdir -p "$WD/logs" "$WD/out"
cd "$WD"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HERE PY
xargs -P "$NPAR" -L 1 bash -c 'o=$(echo "$@" | sed -E "s/.*--out ([^ ]+)\.npz.*/\1/"); o=$(basename "$o");
  "$PY" -u "$HERE/nbval_measure.py" "$@" > "logs/$o.log" 2>&1; echo "$(date +%T) $o exit $?"' _ < "$TASKS"
