#!/bin/bash
#SBATCH --job-name=sonic-head-knockout
#SBATCH --partition=allgroups
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx:1
#SBATCH --output=slurm/logs/head_knockout_%A.out
#SBATCH --error=slurm/logs/head_knockout_%A.err
set -euo pipefail

# Per-(layer, head) AST attention knockout, per-taste r drop on test split.
# Mechanistic claim: which heads of which layers carry which taste's signal.

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/head-knockout-ast"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] head-knockout-ast already locked by $holder; exiting clean"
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

CKPT="$NFS/runs/ast_paper_core/best.pt"
if [[ ! -f "$CKPT" ]]; then
    CKPT="$NFS/runs/ast/best.pt"
fi

echo "[$(date -Is)] running head-knockout on $(hostname); checkpoint=$CKPT"
nvidia-smi || true

uv run sonic-taste-study head-knockout \
    --checkpoint "$CKPT" \
    --split test \
    --max-seconds 10.24 \
    --n-items 40 \
    --top-k 8 \
    --output-dir "$NFS/runs/ast_head_knockout"

echo "[$(date -Is)] done head-knockout"
