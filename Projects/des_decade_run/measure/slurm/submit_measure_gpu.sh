#!/usr/bin/env bash
# One Slurm job = one GPU node measuring every task (simulation x IA model x baryon draw x rotation) of the
# simulations in MANIFEST with one persistent measure_gpu.py process per GPU (tasks dealt round robin).  Resumable:
# finished (set, family) entries with the same configuration hash are skipped, so a resubmission continues.
# Site-specific Slurm options (account, constraint, partition, QOS, time) go on the sbatch command line.
# usage: MEASURE_ENV=site/env_gpu.sh sbatch -N 1 --gpus-per-node=G [-A ACC -C CONSTRAINT -q QOS -t TIME] \
#            submit_measure_gpu.sh MANIFEST [extra measure_gpu.py options, e.g. --stats dst --wavelet complex]
#   NERSC Perlmutter: sbatch -A <acct>_g -C "gpu&hbm40g" -q regular -N 1 --gpus-per-node=4 --exclusive -t 06:00:00 ...
#   Production: MANIFEST chunks of ~80 simulations (make_manifest.sh SUITE 80) with --stats dst i3pcf; whole nodes
#   (i3PCF geometry loads need up to 91 GB host RAM each, serialised per node); see README "GPU production".
#   CESGA FT3 (2 x A100 per node, 32 CPUs per GPU): sbatch -A cscot -p medium -q medium -N 1 --gres=gpu:a100:2 \
#       --cpus-per-task=64 --mem=240G -t 1-00:00:00 ...   (PREFETCH=3, PREP_THREADS=10 use the 32 cores of a GPU)
#   outputs: $STATS_BASE/production/<suite>/<run>/stats_gpu_<model>_b<b>_r<r>.npz (dST),
#            .../stats_gpu_i3pcf_<set>_<model>_b<b>_r<r>.npz (i3PCF; needs a whole node for host memory)
#SBATCH -J dd_measure_gpu
#SBATCH -o logs/%x_%j.out
set -euo pipefail
manifest="${1:?usage: submit_measure_gpu.sh MANIFEST [measure_gpu.py options]}"; shift
source "${MEASURE_ENV:?set MEASURE_ENV=/path/to/site/env_gpu.sh (see env_gpu_template.sh)}"
mapfile -t sims < "$manifest"
# i3PCF: the exact production pair files must be present (copied, never rebuilt; config/I3PCF_PAIRS.md)
if [[ " $* " == *" i3pcf"* ]]; then bash "$MEASURE/slurm/verify_i3pcf_pairs.sh"; fi
ngpu=$(nvidia-smi -L | wc -l)
out="$STATS_BASE/production"
mkdir -p "$out" logs
echo "job ${SLURM_JOB_ID:-local} on ${SLURM_NODELIST:-$(hostname)}: ${#sims[@]} simulations, $ngpu GPUs"
echo "package $(git -C "$LFM" rev-parse HEAD) $(git -C "$LFM" status --porcelain | wc -l) local changes"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
start=$(date +%s)
for ((g = 0; g < ngpu; g++)); do
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$PREP_THREADS "$PYTHON" "$MEASURE/measure_gpu.py" "${sims[@]}" \
        --out "$out" --worker "$g/$ngpu" --prefetch "$PREFETCH" --prep-threads "$PREP_THREADS" "$@" \
        > "logs/measure_gpu_${SLURM_JOB_ID:-local}_gpu$g.log" 2>&1 &
done
fail=0
for p in $(jobs -p); do wait "$p" || fail=1; done
echo "done in $(( $(date +%s) - start )) s (failures: $fail)"
sacct -j "${SLURM_JOB_ID:-0}" --format=JobID,Elapsed,MaxRSS,State 2>/dev/null || true
exit $fail
