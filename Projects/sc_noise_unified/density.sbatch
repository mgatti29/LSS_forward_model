#!/bin/bash
#SBATCH -A des
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J scnu_dens
#SBATCH -o /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/logs/density_%j.log
export OMP_NUM_THREADS=8
PY=/global/cfs/cdirs/m5099/env/pyccl_env/bin/python
G=/global/cfs/cdirs/m5099/GowerSt2/derivatives
for s in runsdsigma8_m2 runsdsigma8_m runsdsigma8_p runsdsigma8_p2 runsdom_m2 runsdom_p2; do
  $PY /global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/build_density.py $G/$s/run000 /pscratch/sd/m/mgatti/sc_noise_unified/density/${s}_run000_delta_1024.npy 16
done
