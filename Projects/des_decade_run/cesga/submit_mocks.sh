#!/usr/bin/env bash
# CESGA FinisTerrae III: mock production on Ice Lake (ilk) nodes.
# One Slurm job = one node = SIMS_PER_NODE simulations in parallel, one task per simulation (no MPI inside
# the driver: it forks process pools, which is unsafe after MPI_Init).  Finished simulations (mocks_done.json)
# are skipped, so a resubmission resumes.
#
# Ice Lake nodes: 64 cores, 247 GB.  At 164-170 GB peak per simulation we run one per node.
# For lighter workloads (halo-only, no baryons) try --ntasks=2 --cpus-per-task=32 if memory allows.
#
# usage: sbatch submit_mocks.sh SUITE MANIFEST
#   SUITE:    simulation suite number (e.g. A, B)
#   MANIFEST: file with one simulation directory per line
#
#SBATCH -A cscot
#SBATCH -J dd_mocks
#SBATCH -p medium
#SBATCH -q medium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail

suite="${1:?usage: submit_mocks.sh SUITE MANIFEST}"
manifest="${2:?usage: submit_mocks.sh SUITE MANIFEST}"

STORE="${STORE:?STORE env var not set}"
LUSTRE="${LUSTRE:?LUSTRE env var not set}"

LFM="${LFM:-$HOME/research/LSS_forward_model}"
FOF_ROOT="${FOF_ROOT:?set FOF_ROOT to the FoF catalogue directory}"
MODELS="${MODELS:-halo}"
export DES_DECADE_INPUTS="${DES_DECADE_INPUTS:-$LUSTRE/des_decade_run_inputs}"

source "$LFM/Projects/des_decade_run/cesga/env.sh"

cd "$LFM/Projects/des_decade_run/cesga"
mkdir -p logs/sims
mapfile -t sims < "$manifest"
echo "job $SLURM_JOB_ID on $SLURM_NODELIST: ${#sims[@]} simulations, $SLURM_NTASKS tasks x $SLURM_CPUS_PER_TASK cpus"
echo "package $(git -C "$LFM" rev-parse HEAD)"

for i in "${!sims[@]}"; do
    sim="${sims[$i]}"
    run=$(basename "$sim")
    if [[ -f "$sim/mocks_done.json" ]]; then echo "skip $sim (done)"; continue; fi
    tar="$FOF_ROOT/${run}.fof.tar.gz"
    extra=()
    [[ -d "$sim/fof" ]] || extra+=(--fof-tar "$tar")
    (
        start=$(date +%s); rc=0
        srun --exclusive -N1 -n1 -c "$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
            python -u "$LFM/Projects/des_decade_run/make_mocks.py" "$sim" --sim-id "runs${suite}/${run}" \
            --models $MODELS --nproc "$SLURM_CPUS_PER_TASK" --cleanup "${extra[@]}" || rc=$?
        echo "$sim exit $rc in $(( $(date +%s) - start )) s"
    ) > "logs/sims/${suite}_${run}_${SLURM_JOB_ID}.log" 2>&1 &
    while (( $(jobs -rp | wc -l) >= SLURM_NTASKS )); do wait -n || true; done
done
wait
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State
