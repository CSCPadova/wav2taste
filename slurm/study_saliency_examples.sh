#!/bin/bash
#SBATCH --job-name=sonic-saliency-examples
#SBATCH --partition=allgroups
#SBATCH --time=00:45:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx:1
#SBATCH --array=0-4
#SBATCH --output=slurm/logs/saliency_examples_%A_%a.out
#SBATCH --error=slurm/logs/saliency_examples_%A_%a.err
set -euo pipefail

ITEM_IDS=(
    valentina_tiramisu
    valentina_radicchio
    valentina_pompelmo
    valentina_diavola
    tasty-musicgen_sweet_24
)
ITEM_ID=${ITEM_IDS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/saliency-item-${ITEM_ID}"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] saliency-item-${ITEM_ID} already locked by $holder; exiting clean"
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

CKPT="$NFS/runs/ast_paper_core/best.pt"
if [[ ! -f "$CKPT" ]]; then
    CKPT="$NFS/runs/ast/best.pt"
fi

OUT_DIR="$NFS/runs/saliency_items/${ITEM_ID}"
mkdir -p "$OUT_DIR"

echo "[$(date -Is)] running single-item saliency for ${ITEM_ID} on $(hostname); checkpoint=${CKPT}"

uv run sonic-taste-study saliency \
    --checkpoint "$CKPT" \
    --split test \
    --item-id "$ITEM_ID" \
    --max-seconds 10.24 \
    --steps 50 \
    --output-dir "$OUT_DIR"

echo "[$(date -Is)] done single-item saliency for ${ITEM_ID}"