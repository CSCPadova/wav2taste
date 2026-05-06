#!/bin/bash
#SBATCH --job-name=sonic-cache
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# Cluster requires a GPU type. Default below; the slurm/submit_cache.sh launcher
# overrides this on the CLI when fanning out across rtx/a40/l40s.
#SBATCH --gres=gpu:rtx:1
#SBATCH --array=0-6
#SBATCH --output=slurm/logs/cache_%A_%a.out
#SBATCH --error=slurm/logs/cache_%A_%a.err
set -euo pipefail

# GPU-bound encoders only. mfcc and vggish run CPU-only via slurm/cache_cpu.sh.
ENCODERS=(clap mert ast encodec hubert panns omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

# Sibling-array lock: submit_cache.sh fans out to three arrays (one per GPU
# type) so the scheduler picks whichever frees up first. The first task per
# encoder to win the mkdir lock runs the cache; the others exit clean.
# (cache.py also short-circuits on cache-exists, but the lock prevents a
# 2-minute race window during the very first run.)
LOCK_DIR="$NFS/cache/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/$ENCODER"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] $ENCODER already locked by job on $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

# Redirect bulk caches to NFS but leave HF_HOME alone so the user's
# `huggingface-cli login` token at ~/.cache/huggingface/token still authenticates
# the private dataset.
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
# Pre-staged audio files; data.py reads from here directly to avoid
# huggingface_hub's per-call WeakFileLock, which fails with EIO on this NFS.
export SONIC_DATASET_DIR=$NFS/dataset_audio
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"

cd /home/spanio/jobs/sonic-taste-regressor

uv sync --no-cache

echo "[$(date -Is)] caching encoder=$ENCODER on $(hostname)"
nvidia-smi || true

uv run sonic-taste-cache \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --batch-size 4 \
    --max-seconds 15.0

echo "[$(date -Is)] done $ENCODER"
