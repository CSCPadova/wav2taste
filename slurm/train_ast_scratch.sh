#!/bin/bash
#SBATCH --job-name=sonic-ast-scratch
#SBATCH --partition=allgroups
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx:1
#SBATCH --output=slurm/logs/ast_scratch_%A.out
#SBATCH --error=slurm/logs/ast_scratch_%A.err
set -euo pipefail

# AST architecture trained from random init with no AudioSet pretraining.
# Same architecture, same epochs, same hyperparameters as the 'full' adaptation
# regime. Isolates the contribution of pretraining from architecture.

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/ast-scratch"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] ast-scratch already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running ast-scratch on $(hostname)"
nvidia-smi || true

uv run sonic-taste-train \
    --encoder ast \
    --from-scratch \
    --tune-mode full \
    --epochs 50 \
    --batch-size 16 \
    --lr 1e-4 \
    --weight-decay 1e-4 \
    --hidden 256 \
    --dropout 0.2 \
    --early-stop-patience 10 \
    --output-dir "$NFS/runs/ast_scratch"

echo "[$(date -Is)] done ast-scratch"
