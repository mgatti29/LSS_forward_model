#!/bin/bash
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 05:00:00
#SBATCH -J scnu_ia
#SBATCH -o /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/logs/ia_%j.log
export OMP_NUM_THREADS=8
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
cd /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified
$PY ia_check.py
