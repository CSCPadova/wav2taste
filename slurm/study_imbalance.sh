#!/bin/bash
#SBATCH --job-name=sonic-imbalance
#SBATCH --partition=allgroups
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/imbalance_%j.out
#SBATCH --error=slurm/logs/imbalance_%j.err
set -euo pipefail

# Run both encoders in a single job: `sonic-taste-study imbalance` already
# loops over --encoders internally and writes per-(encoder, variant) subdirs
# plus one combined summary.json. Splitting it across an sbatch array meant
# the two array tasks raced on the same summary.json and the second writer
# clobbered the first. Single job, ~42s on CPU for 2 encoders.
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor

LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/imbalance"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] imbalance study already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running imbalance study for clap + omar-rq on $(hostname)"

uv run sonic-taste-study imbalance \
    --encoders clap omar-rq \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/imbalance_study" \
    --device cpu

echo "[$(date -Is)] done imbalance study"
