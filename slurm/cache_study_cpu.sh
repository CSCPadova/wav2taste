#!/bin/bash
#SBATCH --job-name=sonic-study-cache-cpu
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/study_cache_cpu_%j.out
#SBATCH --error=slurm/logs/study_cache_cpu_%j.err
set -euo pipefail

ENCODER=vggish
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/cache/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/$ENCODER"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] $ENCODER already locked by job on $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] caching encoder=$ENCODER on $(hostname) (CPU)"

uv run sonic-taste-cache \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --batch-size 4 \
    --max-seconds 15.0 \
    --device cpu

echo "[$(date -Is)] done $ENCODER"