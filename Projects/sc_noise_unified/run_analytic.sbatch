#!/bin/bash
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH -J scnu_analytic
#SBATCH -o /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/logs/analytic_%j.log
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
cd /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified
for s in DESY6 NGC SGC BFD; do $PY analytic.py $s & done; wait
