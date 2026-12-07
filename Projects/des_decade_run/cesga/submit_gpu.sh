#!/usr/bin/env bash
# CESGA FinisTerrae III: GPU job template.
# A100 nodes: 64 cores (2×32), 247 GB RAM, 2× A100 GPUs.
# CESGA requires 32 CPUs per GPU requested.
#
# usage: sbatch submit_gpu.sh [args...]
#
#SBATCH -A cscot
#SBATCH -J dd_gpu
#SBATCH -p medium
#SBATCH -q medium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail

STORE="${STORE:?STORE env var not set}"
LUSTRE="${LUSTRE:?LUSTRE env var not set}"
LFM="${LFM:-$HOME/research/LSS_forward_model}"

module load cuda/12.2.0

source "$LFM/Projects/des_decade_run/cesga/env.sh"

cd "$LFM/Projects/des_decade_run/cesga"
mkdir -p logs

echo "job $SLURM_JOB_ID on $SLURM_NODELIST"
echo "GPUs: $(nvidia-smi -L 2>/dev/null || echo 'nvidia-smi not found')"

# Replace the command below with the actual GPU workload
python -u "$@"

sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State
