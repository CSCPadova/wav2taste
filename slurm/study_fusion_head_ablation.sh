#!/bin/bash
#SBATCH --job-name=sonic-fusion-head-ablation
#SBATCH --partition=allgroups
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/fusion_head_ablation_%A.out
#SBATCH --error=slurm/logs/fusion_head_ablation_%A.err
set -euo pipefail

# Fills the fusion column of the {backbone × head} matrix:
# {AST + VGGish} × {linear, mlp, heteroscedastic, knn, gp}.
# Pure CPU after caches; reuses the existing AST/VGGish caches.

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/fusion-head-ablation"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] fusion-head-ablation already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running fusion-head-ablation on $(hostname)"

uv run sonic-taste-study fusion-head-ablation \
    --encoders ast vggish \
    --variants linear mlp heteroscedastic knn gp \
    --seeds 11 22 33 44 55 \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/fusion_ast_vggish_head_ablation" \
    --device cpu

echo "[$(date -Is)] done fusion-head-ablation"
