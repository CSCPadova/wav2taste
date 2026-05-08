#!/bin/bash
#SBATCH --job-name=sonic-cca
#SBATCH --partition=allgroups
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/cca_%j.out
#SBATCH --error=slurm/logs/cca_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/cca-embeddings"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] cca-embeddings already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running CCA between embeddings and taste targets on $(hostname)"

# Train split (large N) is the reasonable basis for held-out CCA.
uv run sonic-taste-study cca \
    --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc \
    --cache-root "$NFS/cache" \
    --split train \
    --n-components 4 \
    --n-splits 5 \
    --exclude-spicy \
    --seed 42 \
    --output-dir "$NFS/runs/cca_embeddings_train_excl_spicy"

# Optional secondary run including spicy on the train split.
uv run sonic-taste-study cca \
    --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc \
    --cache-root "$NFS/cache" \
    --split train \
    --n-components 5 \
    --n-splits 5 \
    --seed 42 \
    --output-dir "$NFS/runs/cca_embeddings_train_full"

echo "[$(date -Is)] done CCA"
