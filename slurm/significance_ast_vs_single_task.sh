#!/bin/bash
#SBATCH --job-name=sig-ast-single
#SBATCH --partition=allgroups
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/logs/sig_ast_single_%j.out
#SBATCH --error=slurm/logs/sig_ast_single_%j.err
set -euo pipefail

NFS=/nfsd/voce/machine_learning/experiments/sonic-taste-regressor
export HF_HUB_CACHE=$NFS/huggingface_cache/hub
export HF_DATASETS_CACHE=$NFS/huggingface_cache/datasets
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export TORCH_HOME=$NFS/torch_cache
export SONIC_DATASET_DIR=$NFS/dataset_audio

cd /home/spanio/jobs/sonic-taste-regressor
uv sync --no-cache

uv run sonic-taste-study significance \
    --first "$NFS/runs/ast/test_predictions.npz" \
    --second "$NFS/runs/ast_single_task/test_predictions.npz" \
    --first-label ast \
    --second-label ast_single_task \
    --output-dir "$NFS/runs/significance_ast_vs_single_task"