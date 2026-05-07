#!/bin/bash
#SBATCH --job-name=sonic-human-ceiling
#SBATCH --partition=allgroups
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/human_ceiling_%j.out
#SBATCH --error=slurm/logs/human_ceiling_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running human-ceiling on $(hostname)"

AST_PRED="$NFS/runs/ast_paper_core/test_predictions.npz"
[[ -f "$AST_PRED" ]] || AST_PRED="$NFS/runs/ast/test_predictions.npz"
VGGISH_PRED="$NFS/runs/vggish_paper_core/test_predictions.npz"
[[ -f "$VGGISH_PRED" ]] || VGGISH_PRED="$NFS/runs/vggish/test_predictions.npz"

uv run sonic-taste-study human-ceiling \
    --predictions \
        "$AST_PRED" \
        "$VGGISH_PRED" \
        "$NFS/runs/sota/test_predictions.npz" \
        "$NFS/runs/fusion_ast_vggish/test_predictions.npz" \
    --labels ast vggish sota fusion \
    --output-dir "$NFS/runs/human_ceiling"

echo "[$(date -Is)] done human-ceiling"
