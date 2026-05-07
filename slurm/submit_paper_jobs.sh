#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

submit() {
    local script=$1
    shift
    sbatch --parsable "$@" "$script"
}

GPU_TYPES=(rtx a40 l40s)
GPU_CACHE_IDS=()
for gpu in "${GPU_TYPES[@]}"; do
    echo "submitting study GPU cache array on ${gpu}"
    GPU_CACHE_IDS+=("$(submit slurm/cache_study_gpu.sh --job-name="study-cache-${gpu}" --gres="gpu:${gpu}:1")")
done
CPU_CACHE_ID=$(submit slurm/cache_study_cpu.sh --job-name="study-cache-cpu")

CACHE_DEPS=$(IFS=:; echo "${GPU_CACHE_IDS[*]}:$CPU_CACHE_ID")

CORE_ID=$(submit slurm/train_paper_core.sh --dependency="afterok:${CACHE_DEPS}")
SEEDS_ID=$(submit slurm/study_seed_sweeps.sh --dependency="afterok:${CACHE_DEPS}")
SINGLE_ID=$(submit slurm/study_single_task_ast.sh --dependency="afterok:${CACHE_DEPS}")
FUSION_ID=$(submit slurm/study_fusion_ast_vggish.sh --dependency="afterok:${CACHE_DEPS}")
IMBALANCE_ID=$(submit slurm/study_imbalance.sh --dependency="afterok:${CACHE_DEPS}")
ADAPT_ID=$(submit slurm/study_adaptation_ast.sh --dependency="afterok:${CACHE_DEPS}")
SOTA_ID=$(submit slurm/sota.sh)

EXPORT_ID=$(submit slurm/export_core_predictions.sh --dependency="afterok:${CORE_ID}")
SOURCE_ID=$(submit slurm/source_eval_paper.sh --dependency="afterok:${EXPORT_ID}:${SOTA_ID}:${FUSION_ID}:${SINGLE_ID}")
SIG_AST_SOTA_ID=$(submit slurm/significance_ast_vs_sota.sh --dependency="afterok:${EXPORT_ID}:${SOTA_ID}")
SIG_AST_SINGLE_ID=$(submit slurm/significance_ast_vs_single_task.sh --dependency="afterok:${EXPORT_ID}:${SINGLE_ID}")
SIG_FUSION_AST_ID=$(submit slurm/significance_fusion_vs_ast.sh --dependency="afterok:${EXPORT_ID}:${FUSION_ID}")

# ---- ICLR-readiness studies ------------------------------------------------
HUMAN_ID=$(submit slurm/study_human_ceiling.sh --dependency="afterok:${EXPORT_ID}:${SOTA_ID}:${FUSION_ID}")
PERM_ID=$(submit slurm/study_permutation.sh --dependency="afterok:${EXPORT_ID}:${FUSION_ID}")
RETR_ID=$(submit slurm/study_retrieval.sh --dependency="afterok:${EXPORT_ID}:${FUSION_ID}")
CKA_ID=$(submit slurm/study_cka.sh --dependency="afterok:${CACHE_DEPS}")
PROBE_ID=$(submit slurm/study_psychoacoustic_probe.sh --dependency="afterok:${CACHE_DEPS}")
KFOLD_ID=$(submit slurm/study_kfold.sh --dependency="afterok:${CACHE_DEPS}")
SAL_ID=$(submit slurm/study_saliency.sh --dependency="afterok:${CORE_ID}")
XMOD_ID=$(submit slurm/study_crossmodal_verify.sh --dependency="afterok:${CORE_ID}")

echo
echo "Submitted jobs:"
echo "  cache gpu: ${GPU_CACHE_IDS[*]}"
echo "  cache cpu: $CPU_CACHE_ID"
echo "  core train: $CORE_ID"
echo "  seed sweeps: $SEEDS_ID"
echo "  single-task ast: $SINGLE_ID"
echo "  fusion ast+vggish: $FUSION_ID"
echo "  imbalance clap/omar-rq: $IMBALANCE_ID"
echo "  adaptation ast: $ADAPT_ID"
echo "  sota: $SOTA_ID"
echo "  export core predictions: $EXPORT_ID"
echo "  source eval: $SOURCE_ID"
echo "  significance ast vs sota: $SIG_AST_SOTA_ID"
echo "  significance ast vs single-task: $SIG_AST_SINGLE_ID"
echo "  significance fusion vs ast: $SIG_FUSION_AST_ID"
echo "  human ceiling: $HUMAN_ID"
echo "  permutation tests (array): $PERM_ID"
echo "  retrieval: $RETR_ID"
echo "  cka: $CKA_ID"
echo "  psychoacoustic probe: $PROBE_ID"
echo "  kfold (array): $KFOLD_ID"
echo "  saliency (gpu): $SAL_ID"
echo "  crossmodal verify (array): $XMOD_ID"
echo
echo "Watch with: squeue --me"