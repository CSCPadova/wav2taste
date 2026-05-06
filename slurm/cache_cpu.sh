#!/bin/bash
#SBATCH --job-name=sonic-cache-cpu
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-8
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/cache_%A_%a.out
#SBATCH --error=slurm/logs/cache_%A_%a.err
set -euo pipefail

# CPU fallback for the cache pipeline. mfcc + vggish are always cheap on CPU;
# the heavier transformer/CNN encoders are also runnable here as a backup
# when the GPU queue is slow to schedule. cache.py short-circuits on
# cache-exists, and the NFS lock below prevents racing with the GPU array
# in slurm/cache_encoders.sh — whichever (CPU or GPU) wins the lock per
# encoder runs the work; the other exits clean.
ENCODERS=(mfcc vggish clap mert ast encodec hubert panns omar-rq)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

# Same NFS lock as the GPU script so a CPU run and a (hypothetical) GPU run of
# the same encoder won't double-write the cache. cache.py also short-circuits
# on cache-exists, but the lock closes the race window during a fresh build.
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

echo "[$(date -Is)] caching encoder=$ENCODER on $(hostname) (CPU)"

uv run sonic-taste-cache \
    --encoder "$ENCODER" \
    --cache-root "$NFS/cache" \
    --batch-size 4 \
    --max-seconds 15.0 \
    --device cpu

echo "[$(date -Is)] done $ENCODER"
