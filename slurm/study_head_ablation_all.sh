#!/bin/bash
#SBATCH --job-name=sonic-head-ablation-all
#SBATCH --partition=allgroups
#SBATCH --time=01:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/head_ablation_all_%A_%a.out
#SBATCH --error=slurm/logs/head_ablation_all_%A_%a.err
#SBATCH --array=0-8
set -euo pipefail

ENCODERS=(ast vggish panns hubert encodec mert clap omar-rq mfcc)
ENCODER=${ENCODERS[$SLURM_ARRAY_TASK_ID]}

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/head-ablation-${ENCODER}"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] head-ablation-${ENCODER} already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running head-ablation for ${ENCODER} on $(hostname)"

uv run sonic-taste-study head-ablation \
    --encoder "$ENCODER" \
    --variants linear mlp heteroscedastic knn gp \
    --seeds 11 22 33 44 55 \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/${ENCODER}_head_ablation" \
    --device cpu

echo "[$(date -Is)] done head-ablation for ${ENCODER}"
