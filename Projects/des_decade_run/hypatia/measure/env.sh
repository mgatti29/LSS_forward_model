# Hypatia site environment of the measurement jobs (MEASURE_ENV for ../../measure/slurm/*.sh; template: env_template.sh).
LFM=${LFM:-/share/lustre/mgatti/LSS_forward_model}
MOCKS_BASE=${MOCKS_BASE:-/share/lustre/mgatti/mocks}
STATS_BASE=${STATS_BASE:-/share/lustre/mgatti/des_decade_stats}
export LFM_SCRATCH=${LFM_SCRATCH:-/share/lustre/mgatti/measure_scratch}   # smoothed maps, ~1.5 GB per worker
MEASURE=$LFM/Projects/des_decade_run/measure
export PYTHONPATH=$LFM${PYTHONPATH:+:$PYTHONPATH}
module purge
source /share/rcifdata/mgatti/miniforge3/etc/profile.d/conda.sh
conda activate /share/rcifdata/mgatti/conda_envs/lss_py
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHON=$(command -v python)
export CPUS_PER_WORKER_FACTOR=${CPUS_PER_WORKER_FACTOR:-1}   # srun -c = factor x threads (2 on SMT nodes as at NERSC)
mkdir -p "$LFM_SCRATCH"
