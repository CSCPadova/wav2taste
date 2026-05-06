#!/bin/bash
#SBATCH --job-name=sonic-source-eval
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/source_eval_%j.out
#SBATCH --error=slurm/logs/source_eval_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running source-aware evaluation"

uv run sonic-taste-study source-eval \
    --predictions \
        "$NFS/runs/ast/test_predictions.npz" \
        "$NFS/runs/vggish/test_predictions.npz" \
        "$NFS/runs/sota/test_predictions.npz" \
        "$NFS/runs/fusion_ast_vggish/test_predictions.npz" \
        "$NFS/runs/ast_single_task/test_predictions.npz" \
    --labels ast vggish sota fusion_ast_vggish ast_single_task \
    --output-dir "$NFS/runs/source_eval"

echo "[$(date -Is)] done source-aware evaluation"