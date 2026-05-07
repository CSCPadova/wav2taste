#!/bin/bash
#SBATCH --job-name=sonic-crossmodal
#SBATCH --partition=allgroups
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/crossmodal_%A_%a.out
#SBATCH --error=slurm/logs/crossmodal_%A_%a.err
#SBATCH --array=0-1
set -euo pipefail

ENCODERS=(ast vggish)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

CKPT="$NFS/runs/${ENCODER}_paper_core/best.pt"
if [[ ! -f "$CKPT" ]]; then
    CKPT="$NFS/runs/${ENCODER}/best.pt"
fi

echo "[$(date -Is)] running crossmodal-verify for ${ENCODER} on $(hostname); checkpoint=${CKPT}"

uv run sonic-taste-study crossmodal-verify \
    --checkpoint "$CKPT" \
    --device cpu \
    --output-dir "$NFS/runs/crossmodal_${ENCODER}"

echo "[$(date -Is)] done crossmodal-verify for ${ENCODER}"
