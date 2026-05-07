#!/bin/bash
#SBATCH --job-name=sonic-scaling
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/scaling_%A_%a.out
#SBATCH --error=slurm/logs/scaling_%A_%a.err
set -euo pipefail

# Train-size scaling curves at fixed MLP head: AST, VGGish, AST+VGGish fusion.
# 4 fractions × 3 seeds. Pure CPU after caches.

CONFIGS=(
    "ast"
    "vggish"
    "ast vggish"
)
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
TAG=$(echo "$CONFIG" | tr ' ' '_')

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/scaling-${TAG}"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] scaling-${TAG} already locked by $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO_DIR"
uv sync --all-groups --no-cache

echo "[$(date -Is)] running scaling for ${TAG} on $(hostname)"

uv run sonic-taste-study scaling \
    --encoders $CONFIG \
    --fractions 0.1 0.3 0.6 1.0 \
    --seeds 11 22 33 \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/scaling_${TAG}" \
    --device cpu

echo "[$(date -Is)] done scaling for ${TAG}"
