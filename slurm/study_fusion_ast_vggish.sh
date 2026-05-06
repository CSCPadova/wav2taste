#!/bin/bash
#SBATCH --job-name=sonic-fusion
#SBATCH --partition=allgroups
#SBATCH --time=06:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/fusion_ast_vggish_%j.out
#SBATCH --error=slurm/logs/fusion_ast_vggish_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/fusion-ast-vggish"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] AST+VGGish fusion already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running AST+VGGish fusion on $(hostname)"

uv run sonic-taste-study fusion \
    --encoders ast vggish \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/fusion_ast_vggish" \
    --device cpu

echo "[$(date -Is)] done AST+VGGish fusion"