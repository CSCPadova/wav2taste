#!/bin/bash
#SBATCH --job-name=sonic-layer-ablation
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4
#SBATCH --output=slurm/logs/layer_ablation_%A_%a.out
#SBATCH --error=slurm/logs/layer_ablation_%A_%a.err
set -euo pipefail

ENCODERS=(ast hubert mert clap omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/layer-ablation-${ENCODER}"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] layer-ablation-${ENCODER} already locked by $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO_DIR"
uv sync --all-groups --no-cache

echo "[$(date -Is)] running layer-ablation for ${ENCODER} on $(hostname)"

uv run sonic-taste-study layer-ablation \
    --encoder "$ENCODER" \
    --variants mlp \
    --seeds 11 22 33 \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/${ENCODER}_layer_ablation" \
    --device cpu

echo "[$(date -Is)] done layer-ablation for ${ENCODER}"
