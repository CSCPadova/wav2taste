#!/bin/bash
#SBATCH --job-name=sonic-retrieval
#SBATCH --partition=allgroups
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/retrieval_%j.out
#SBATCH --error=slurm/logs/retrieval_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running retrieval-by-taste-profile on $(hostname)"

PRED="$NFS/runs/fusion_ast_vggish/test_predictions.npz"
if [[ ! -f "$PRED" ]]; then
    PRED="$NFS/runs/ast_paper_core/test_predictions.npz"
fi

uv run sonic-taste-study retrieval \
    --predictions "$PRED" \
    --query dessert dark-chocolate umami-savory citrus chili-burn \
    --k 5 10 20 \
    --output-dir "$NFS/runs/retrieval"

echo "[$(date -Is)] done retrieval"
