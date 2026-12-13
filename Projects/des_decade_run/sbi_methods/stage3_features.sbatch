#!/bin/bash
#SBATCH -A des -C cpu -q regular -N 1 --exclusive -t 02:00:00 -J sbim_feat
#SBATCH -o /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/logs/%x_%j.log
# Stage 3 features: peaks (+ totals), pdf, minkowski of the LCDM CPU archive and the observed data.
source /pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/sbi_methods/env.sh
$PY -u build_features.py $SBIM_ROOT/features --stats peaks pdf minkowski --procs 48
