#!/bin/bash
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 05:00:00
#SBATCH -J scnu_mc_mdet
#SBATCH -o /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/logs/mc_mdet_%j.log
export OMP_NUM_THREADS=8
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
cd /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified
$PY mc.py DESY6 4 & $PY mc.py NGC 4 & $PY mc.py SGC 4 & wait
