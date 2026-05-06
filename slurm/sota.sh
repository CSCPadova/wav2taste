#!/bin/bash
#SBATCH --job-name=sonic-sota
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/sota_%j.out
#SBATCH --error=slurm/logs/sota_%j.err
set -euo pipefail

# Paper baseline: evaluate the 5 separate csc-unipd/ast-finetuned-{taste}
# regressors on the test split. Pure inference, CPU is fine.
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio
mkdir -p "$NFS/runs/sota"

cd /home/spanio/jobs/sonic-taste-regressor

uv sync --no-cache

echo "[$(date -Is)] running sota baseline on $(hostname) (CPU)"

uv run sonic-taste-sota \
    --output-dir "$NFS/runs/sota" \
    --save-predictions "$NFS/runs/sota/test_predictions.npz" \
    --label sota \
    --device cpu

echo "[$(date -Is)] done sota"
