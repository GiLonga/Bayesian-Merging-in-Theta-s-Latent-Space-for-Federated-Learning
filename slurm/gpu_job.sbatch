#!/bin/bash
# Generic single-GPU job wrapper.
#   sbatch slurm/gpu_job.sbatch scripts/probe_theta.py
#   sbatch slurm/gpu_job.sbatch scripts/round_trip.py --refine-steps 0 10 20
#SBATCH --job-name=theta
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
# NOTE: GPU-a100/GPU-a100s nodes currently have a broken CUDA driver state
# (nvidia-smi works but torch.cuda.init() fails for every env). Steer to the
# partitions confirmed working on 2026-12-09: a40, rtx6000 (Blackwell), l40s.
#SBATCH --partition=GPU-a40,GPU-rtx6000,GPU-l40s
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# Activate the theta env by PATH prepend (avoids micromamba cache-lock contention).
export PATH=/home/e12544667/.local/share/mamba/envs/theta/bin:$PATH
# Keep all HF downloads inside the project's gitignored data dir.
export HF_HOME="${SLURM_SUBMIT_DIR:-.}/data/hf_cache"
mkdir -p "$HF_HOME" logs

echo "host $(hostname)  $(date)  cpus ${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python --version
python "$@"
