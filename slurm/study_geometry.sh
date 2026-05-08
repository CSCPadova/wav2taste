#!/bin/bash
#SBATCH --job-name=sonic-geometry
#SBATCH --partition=allgroups
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/geometry_%j.out
#SBATCH --error=slurm/logs/geometry_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/geometry"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] geometry already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running stimulus-geometry probe on $(hostname)"

declare -A CONFIGS=(
    [ast]="$NFS/runs/ast/test_predictions.npz"
    [vggish]="$NFS/runs/vggish/test_predictions.npz"
    [fusion_ast_vggish]="$NFS/runs/fusion_ast_vggish/test_predictions.npz"
    [ast_single_task]="$NFS/runs/ast_single_task/test_predictions.npz"
    [sota]="$NFS/runs/sota/test_predictions.npz"
)
for label in "${!CONFIGS[@]}"; do
    pred="${CONFIGS[$label]}"
    if [ ! -f "$pred" ]; then
        echo "[$(date -Is)] missing $pred -- skipping $label"
        continue
    fi
    echo "[$(date -Is)] geometry on $label"
    uv run sonic-taste-study geometry \
        --predictions "$pred" \
        --n-permutations 10000 \
        --seed 42 \
        --output-dir "$NFS/runs/geometry_${label}"
done

echo "[$(date -Is)] done geometry"
