#!/bin/bash
# Submit cache jobs:
#   - slurm/cache_encoders.sh once per allowed GPU type (rtx/a40/l40s) for
#     the 7 GPU-bound encoders. The cluster enforces a typed --gres, so we
#     can't ask for "any of {rtx,a40,l40s}" in one submission — we queue all
#     three and let NFS locking inside the array job pick whichever starts
#     first for each encoder.
#   - slurm/cache_cpu.sh once for mfcc + vggish (no GPU needed).
set -euo pipefail
cd "$(dirname "$0")/.."

GPU_TYPES=(rtx a40 l40s)
for gpu in "${GPU_TYPES[@]}"; do
    echo "submitting --gres=gpu:${gpu}:1 (7 encoders)"
    sbatch \
        --gres="gpu:${gpu}:1" \
        --job-name="sonic-cache-${gpu}" \
        slurm/cache_encoders.sh
done

echo "submitting CPU job (mfcc, vggish)"
sbatch slurm/cache_cpu.sh

echo
echo "Submitted ${#GPU_TYPES[@]} GPU arrays of 7 tasks each (${#GPU_TYPES[@]} * 7 = $((${#GPU_TYPES[@]} * 7)) total)"
echo "plus 1 CPU array of 2 tasks. Only the first task to start per encoder"
echo "runs the work — the rest see the NFS lock or the existing cache and"
echo "exit clean in seconds."
echo
echo "Watch with: squeue --me"
