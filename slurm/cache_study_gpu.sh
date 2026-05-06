#!/bin/bash
#SBATCH --job-name=sonic-study-cache-gpu
#SBATCH --partition=allgroups
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx:1
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/study_cache_gpu_%A_%a.out
#SBATCH --error=slurm/logs/study_cache_gpu_%A_%a.err
set -euo pipefail

ENCODERS=(ast clap omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/cache/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/$ENCODER"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] $ENCODER already locked by job on $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] caching encoder=$ENCODER on $(hostname)"
nvidia-smi || true

uv run sonic-taste-cache \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --batch-size 4 \
    --max-seconds 15.0

echo "[$(date -Is)] done $ENCODER"