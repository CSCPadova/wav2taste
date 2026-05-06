#!/bin/bash
#SBATCH --job-name=sonic-cache
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# --gres=gpu:1 (no type) lets the scheduler dispatch to whichever of rtx/a40/l40s
# frees up first. We exclude runner-[04-06] because those nodes ship a Quadro
# P2000 (5 GB vRAM) — too small for CLAP/MERT/AST/HuBERT/PANNs.
#SBATCH --gres=gpu:1
#SBATCH --exclude=runner-[04-06]
#SBATCH --array=0-8
#SBATCH --output=slurm/logs/cache_%A_%a.out
#SBATCH --error=slurm/logs/cache_%A_%a.err
set -euo pipefail

# One job per encoder. mfcc gets a GPU it won't use — the waste is seconds.
ENCODERS=(mfcc clap mert ast encodec vggish hubert panns omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

# Redirect bulk caches to NFS but leave HF_HOME alone so the user's
# `huggingface-cli login` token at ~/.cache/huggingface/token still authenticates
# the private dataset.
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"

cd /home/spanio/jobs/sonic-taste-regressor

uv sync --no-cache

echo "[$(date -Is)] caching embeddings for encoder=$ENCODER on $(hostname)"
nvidia-smi || true

uv run sonic-taste-cache \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --batch-size 4 \
    --max-seconds 10.0

echo "[$(date -Is)] done $ENCODER"
