#!/bin/bash
#SBATCH --job-name=sonic-export-core
#SBATCH --partition=allgroups
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
#SBATCH --output=slurm/logs/export_core_%A_%a.out
#SBATCH --error=slurm/logs/export_core_%A_%a.err
set -euo pipefail

MODELS=(ast vggish)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] exporting predictions for $MODEL"

uv run sonic-taste-eval \
    --checkpoint "$NFS/runs/$MODEL/best.pt" \
    --cache-root "$NFS/cache" \
    --save-predictions "$NFS/runs/$MODEL/test_predictions.npz" \
    --label "$MODEL" \
    --device cpu

echo "[$(date -Is)] done export $MODEL"