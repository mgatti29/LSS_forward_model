#!/bin/bash
# Cosmology-dependent N-body validation: incorporate whatever Hypatia measurements are in <workdir>/out/runs*/run*/.
#   1. nbval_import_hypatia.py  converts new / changed dmo_cls_nside1024.npz into out/hyp_<suite>_<run>.npz
#   2. nbval_compare.py         theory for every hyp_* run  -> results_hyp/
#   3. nbval_cosmo_figures.py   figures + cosmo_trends_<sample>.json (base results_v2: Fiducial + derivative boxes)
# Run on a compute node (interactive: srun --jobid=<id> --overlap --cpu-bind=none bash run_hypatia_validation.sh).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/global/cfs/cdirs/m5099/env/pyccl_env/bin/python}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-64}
cd "$HERE"
$PY nbval_import_hypatia.py
$PY nbval_compare.py --pattern 'hyp_*.npz' --tag _hyp
$PY nbval_cosmo_figures.py --base _v2 --extra _hyp
