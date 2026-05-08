#!/bin/bash
#SBATCH --job-name=sonic-pvr
#SBATCH --partition=allgroups
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=slurm/logs/pvr_%j.out
#SBATCH --error=slurm/logs/pvr_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/predictability-vs-reliability"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] pvr already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running predictability-vs-reliability on $(hostname)"

uv run sonic-taste-study predictability-vs-reliability \
    --predictions \
        "$NFS/runs/ast/test_predictions.npz" \
        "$NFS/runs/vggish/test_predictions.npz" \
        "$NFS/runs/fusion_ast_vggish/test_predictions.npz" \
        "$NFS/runs/ast_single_task/test_predictions.npz" \
        "$NFS/runs/sota/test_predictions.npz" \
    --labels ast vggish fusion ast_single_task sota \
    --output-dir "$NFS/runs/predictability_vs_reliability"

echo "[$(date -Is)] done predictability-vs-reliability"
