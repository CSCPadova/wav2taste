#!/bin/bash
#SBATCH --job-name=sonic-saliency
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=slurm/logs/saliency_%j.out
#SBATCH --error=slurm/logs/saliency_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/saliency"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] saliency already locked by $holder; exiting clean"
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

CKPT="$NFS/runs/ast_paper_core/best.pt"
if [[ ! -f "$CKPT" ]]; then
    CKPT="$NFS/runs/ast/best.pt"
fi

echo "[$(date -Is)] running saliency on $(hostname); checkpoint=${CKPT}"

uv run sonic-taste-study saliency \
    --checkpoint "$CKPT" \
    --split test \
    --max-seconds 10.24 \
    --n-items 40 \
    --steps 50 \
    --output-dir "$NFS/runs/saliency_ast"

echo "[$(date -Is)] done saliency"
