#!/bin/bash
#SBATCH --job-name=sonic-kfold
#SBATCH --partition=allgroups
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/kfold_%A_%a.out
#SBATCH --error=slurm/logs/kfold_%A_%a.err
#SBATCH --array=0-1
set -euo pipefail

ENCODERS=(ast vggish)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/kfold-${ENCODER}"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] kfold-${ENCODER} already locked by $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running kfold for ${ENCODER} on $(hostname)"

uv run sonic-taste-study kfold \
    --encoder "$ENCODER" \
    --folds 5 \
    --kfold-seed 42 \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/${ENCODER}_kfold" \
    --device cpu

echo "[$(date -Is)] done kfold for ${ENCODER}"
