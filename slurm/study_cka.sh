#!/bin/bash
#SBATCH --job-name=sonic-cka
#SBATCH --partition=allgroups
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/cka_%j.out
#SBATCH --error=slurm/logs/cka_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/cka"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] cka already locked by $holder; exiting clean"
    exit 0
fi
echo "$(hostname) jobid=${SLURM_JOB_ID}" > "$LOCK/host"
trap 'rm -rf "$LOCK"' EXIT

export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

echo "[$(date -Is)] running CKA on $(hostname)"

uv run sonic-taste-study cka \
    --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc \
    --cache-root "$NFS/cache" \
    --split test \
    --output-dir "$NFS/runs/cka_all_encoders"

echo "[$(date -Is)] done CKA"
