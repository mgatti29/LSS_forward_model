#!/bin/bash
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J scnu_prep
#SBATCH -o /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/logs/prep_%j.log
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
cd /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified
$PY prep_catalogue.py DESY6 0 1 &
$PY prep_catalogue.py NGC 0 1 &
$PY prep_catalogue.py SGC 0 1 &
wait
$PY prep_catalogue.py BFD 0 1
