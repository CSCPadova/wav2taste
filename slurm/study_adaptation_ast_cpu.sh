#!/bin/bash
#SBATCH --job-name=sonic-adapt-ast-cpu
#SBATCH --partition=allgroups
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=24
#SBATCH --output=slurm/logs/adaptation_ast_cpu_%j.out
#SBATCH --error=slurm/logs/adaptation_ast_cpu_%j.err
set -euo pipefail

# CPU sibling of study_adaptation_ast.sh. Shares the NFS lock at
# runs/.locks/adaptation-ast, so whichever (CPU or GPU) starts first wins
# and the other exits clean. Full fine-tuning of AST (~86M params) on CPU
# is slow but feasible at this dataset size (269 train samples, 50 epochs
# with early stopping). With 24 CPU cores torch can parallelize forward+
# backward; expect ~5-10h walltime for the full regime.
NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
LOCK_DIR="$NFS/runs/.locks"
mkdir -p "$LOCK_DIR"
LOCK="$LOCK_DIR/adaptation-ast"
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/host" 2>/dev/null || echo "?")
    echo "[$(date -Is)] AST adaptation study already locked by $holder; exiting clean"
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

echo "[$(date -Is)] running AST adaptation study on $(hostname) (CPU)"

uv run sonic-taste-study adaptation \
    --encoders ast \
    --cache-root "$NFS/cache" \
    --output-dir "$NFS/runs/adaptation_study" \
    --device cpu

echo "[$(date -Is)] done AST adaptation study"
