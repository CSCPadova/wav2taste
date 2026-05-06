#!/bin/bash
#SBATCH --job-name=sonic-adapt-ast
#SBATCH --partition=allgroups
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=slurm/logs/adaptation_ast_%j.out
#SBATCH --error=slurm/logs/adaptation_ast_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/adaptation-ast"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] AST adaptation study already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running AST adaptation study on $(hostname)"
nvidia-smi || true

uv run sonic-taste-study adaptation \
    --encoders ast \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/adaptation_study" \
    --device cuda

echo "[$(date -Is)] done AST adaptation study"