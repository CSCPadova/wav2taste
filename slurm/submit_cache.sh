#!/bin/bash
# Submit slurm/cache_encoders.sh once per allowed GPU type. The cluster
# enforces a typed --gres, so we can't ask for "any of {rtx,a40,l40s}" in a
# single submission — instead we queue all three and let NFS locking inside
# the array job pick the first one to actually start for each encoder.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU_TYPES=(rtx a40 l40s)
for gpu in "${GPU_TYPES[@]}"; do
    echo "submitting --gres=gpu:${gpu}:1"
    sbatch \
        --gres="gpu:${gpu}:1" \
        --job-name="sonic-cache-${gpu}" \
        slurm/cache_encoders.sh
done

echo
echo "Submitted ${#GPU_TYPES[@]} arrays of 9 tasks each (27 total)."
echo "Only the first to start for each encoder runs the work — the rest"
echo "see the NFS lock or the existing cache and exit clean in seconds."
echo
echo "Watch with: squeue --me"
