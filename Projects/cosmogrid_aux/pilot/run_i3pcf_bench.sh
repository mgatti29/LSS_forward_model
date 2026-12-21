#!/bin/bash
# i3PCF profiling benchmark (cg_aux_v1 follow-up, 2026-12-20): 16 runs x 4 rotations x 4 samples, frozen production
# command (baseline: measure_gpu.py --stats i3pcf, production scale groups, prefetch 2 x 8) vs the CosmoGrid wrapper
# (production/cg_i3pcf_fast.py: one scale group, prefetch 6 x 4).  Outputs compared by cg_i3pcf_compare.py.
#SBATCH -A des_g
#SBATCH -q regular
#SBATCH -C gpu&hbm80g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 02:00:00
#SBATCH -J cg_i3bench
#SBATCH -o /pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/i3pcf_bench/logs/%x_%j.out
set -uo pipefail
B=/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/i3pcf_bench
P=/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot
HERE=/global/u2/m/mgatti/LSS_forward_model/Projects/cosmogrid_aux
export LFM=/pscratch/sd/m/mgatti/lfm_sc_lpor_batched MOCKS_BASE=x STATS_BASE=x
source $LFM/Projects/des_decade_run/measure/slurm/env_gpu_nersc.sh
SIMS=($P/mocks/grid/cosmo_002971/run_0 $P/mocks/grid/cosmo_002971/run_0_dmo $P/mocks/grid/cosmo_172798/run_0
      $P/mocks/grid/cosmo_172798/run_0_dmo $P/mocks/grid/cosmo_188195/run_0 $P/mocks/grid/cosmo_188195/run_0_dmo
      $P/mocks/grid/cosmo_204482/run_0 $P/mocks/grid/cosmo_204482/run_0_dmo $P/mocks/fiducial/cosmo_fiducial/run_0000
      $P/mocks/fiducial/cosmo_fiducial/run_0000_dmo $P/noise_calib/mocks/grid/cosmo_172798/run_1
      $P/noise_calib/mocks/grid/cosmo_172798/run_2 $P/noise_calib/mocks/grid/cosmo_172798/run_3
      $P/noise_calib/mocks/grid/cosmo_172798/run_4 $P/noise_calib/mocks/grid/cosmo_172798/run_5
      $P/noise_calib/mocks/grid/cosmo_172798/run_6)
( while true; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 10; done ) > $B/logs/mon_${SLURM_JOB_ID}.txt &
MON=$!
cd $MEASURE
for MODE in fast base; do
  T0=$(date +%s); PIDS=()
  for g in 0 1 2 3; do
    if [ $MODE = base ]; then
      CUDA_VISIBLE_DEVICES=$g $PYTHON -u measure_gpu.py "${SIMS[@]}" --models noia --baryons 0 --rots 0 1 2 3 --stats i3pcf \
        --out $B/$MODE --worker $g/4 > $B/logs/${MODE}_$g.log 2>&1 &
    else
      CG_I3PCF_GROUPS=all CUDA_VISIBLE_DEVICES=$g $PYTHON -u $HERE/production/cg_i3pcf_fast.py "${SIMS[@]}" --models noia \
        --baryons 0 --rots 0 1 2 3 --stats i3pcf --out $B/$MODE --worker $g/4 --prefetch 6 --prep-threads 4 \
        > $B/logs/${MODE}_$g.log 2>&1 &
    fi
    PIDS+=($!)
  done
  OK=1; for p in "${PIDS[@]}"; do wait $p || OK=0; done
  echo "$MODE: $(( $(date +%s) - T0 )) s ok=$OK  (start $T0)"
done
kill $MON
