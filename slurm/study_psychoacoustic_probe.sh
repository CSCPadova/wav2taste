#!/bin/bash
#SBATCH --job-name=sonic-psychoacoustic
#SBATCH --partition=allgroups
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/psychoacoustic_%j.out
#SBATCH --error=slurm/logs/psychoacoustic_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/psychoacoustic-probe"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] psychoacoustic-probe already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running psychoacoustic-probe on $(hostname)"

uv run sonic-taste-study psychoacoustic-probe \
    --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc \
    --cache-root "$NFS/cache" \
    --feature-sr 16000 \
    --max-seconds 15.0 \
    --alpha 1.0 \
    --n-splits 5 \
    --splits train val test \
    --output-dir "$NFS/runs/psychoacoustic_probe"

echo "[$(date -Is)] done psychoacoustic-probe"
