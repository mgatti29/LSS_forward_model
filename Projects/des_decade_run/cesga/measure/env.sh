# CESGA FinisTerrae III site environment of the measurement jobs (MEASURE_ENV for ../../measure/slurm/*.sh; template: env_template.sh).
STORE="${STORE:?STORE not set — run from a CESGA login/compute node}"
LUSTRE="${LUSTRE:?LUSTRE not set — run from a CESGA login/compute node}"
LFM=${LFM:-$HOME/research/LSS_forward_model}
MOCKS_BASE=${MOCKS_BASE:-$LUSTRE/mocks}
STATS_BASE=${STATS_BASE:-$STORE/des_decade_stats}
export LFM_SCRATCH=${LFM_SCRATCH:-$LUSTRE/measure_scratch}
MEASURE=$LFM/Projects/des_decade_run/measure
eval "$(conda shell.bash hook)"
conda activate "$STORE/conda_envs/lss_py"
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHON=$(command -v python)
export PYTHONPATH=$LFM${PYTHONPATH:+:$PYTHONPATH}
export CPUS_PER_WORKER_FACTOR=${CPUS_PER_WORKER_FACTOR:-1}
mkdir -p "$LFM_SCRATCH"
