#!/bin/bash
#SBATCH --job-name=sonic-paper-core
#SBATCH --partition=allgroups
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
#SBATCH --output=slurm/logs/paper_core_%A_%a.out
#SBATCH --error=slurm/logs/paper_core_%A_%a.err
set -euo pipefail

ENCODERS=(ast vggish)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/paper-core-$ENCODER"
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
    --epochs 50 \
    --device cpu

echo "[$(date -Is)] done $ENCODER"