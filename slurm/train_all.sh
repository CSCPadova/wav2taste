#!/bin/bash
#SBATCH --job-name=sonic-train
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-8
#SBATCH --output=slurm/logs/train_%A_%a.out
#SBATCH --error=slurm/logs/train_%A_%a.err
set -euo pipefail

# Train one MLP head per encoder over its precomputed cache. The encoder is
# frozen and the head is small, so CPU is plenty — no GPU needed. Each task
# writes to runs/<encoder>/ on NFS.
ENCODERS=(mfcc vggish clap mert ast encodec hubert panns omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

# Optional positional override for epoch budget. Default mirrors train.py's
# default; bump it for encoders that were still improving when the budget
# ran out (early-stopping caps the actual run length anyway).
EPOCHS=${1:-50}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

# Lock prevents two array tasks (e.g. accidental double-submit) from racing
# on the same runs/<encoder>/ directory.
LOCK_DIR="$NFS/runs/.locks"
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
mkdir -p "$NFS/runs"

cd /home/spanio/jobs/sonic-taste-regressor

uv sync --no-cache

echo "[$(date -Is)] training encoder=$ENCODER on $(hostname) (CPU)"

uv run sonic-taste-train \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/$ENCODER" \
    --epochs "$EPOCHS" \
    --device cpu

echo "[$(date -Is)] done $ENCODER"
