# Site environment of the measurement jobs: copy to <site>/env.sh, edit, and pass it as MEASURE_ENV=/path/env.sh.
# Sourced by submit_measure.sh and bench.sh.  Only numpy, scipy, healpy (+ the package) are needed: no GPU, no CCL/CAMB.
LFM=${LFM:-/path/to/LSS_forward_model}                       # git clone (GitHub main)
MOCKS_BASE=${MOCKS_BASE:-/path/to/mocks}                     # <MOCKS_BASE>/runs<SUITE>/run<NNN>/mock_*.npy
STATS_BASE=${STATS_BASE:-/path/to/des_decade_stats}          # outputs: <STATS_BASE>/<stage>/runs<SUITE>/run<NNN>/
export LFM_SCRATCH=${LFM_SCRATCH:-/path/to/fast/scratch}     # smoothed maps, ~1.5 GB per worker; not RAM-backed tmpfs
MEASURE=$LFM/Projects/des_decade_run/measure
# activate an environment with python >= 3.9, numpy, scipy, healpy >= 1.16 (e.g. conda activate ...)
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHON=$(command -v python)
export PYTHONPATH=$LFM${PYTHONPATH:+:$PYTHONPATH}            # or pip install -e $LFM
export CPUS_PER_WORKER_FACTOR=${CPUS_PER_WORKER_FACTOR:-1}   # srun -c = factor x threads: 2 on SMT nodes (Perlmutter), else 1
mkdir -p "$LFM_SCRATCH"
