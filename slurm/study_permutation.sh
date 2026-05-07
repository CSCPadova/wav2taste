#!/bin/bash
#SBATCH --job-name=sonic-permutation
#SBATCH --partition=allgroups
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/permutation_%A_%a.out
#SBATCH --error=slurm/logs/permutation_%A_%a.err
#SBATCH --array=0-2
set -euo pipefail

LABELS=(ast vggish fusion_ast_vggish)
LABEL=${LABELS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running permutation-test for ${LABEL} on $(hostname)"

PRED_DIR="$NFS/runs/${LABEL}_paper_core"
if [[ ! -f "$PRED_DIR/test_predictions.npz" ]]; then
    PRED_DIR="$NFS/runs/${LABEL}"
fi

uv run sonic-taste-study permutation-test \
    --predictions "$PRED_DIR/test_predictions.npz" \
    --n-permutations 1000 \
    --seed 42 \
    --output-dir "$NFS/runs/permutation_${LABEL}"

echo "[$(date -Is)] done permutation-test for ${LABEL}"
