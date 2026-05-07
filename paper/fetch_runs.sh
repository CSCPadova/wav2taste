#!/bin/bash
# Pull the summary.json files needed by paper/make_figures.py into a local
# mirror, plus the auto-generated CKA heatmap PNG into paper/figures/.
#
# Usage: bash paper/fetch_runs.sh   (run from repo root or paper/)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL="$REPO_ROOT/paper/runs_local"
FIGS="$REPO_ROOT/paper/figures"
REMOTE="dei:/nfsd/voce/machine_learning/experiments/sonic-taste-regressor/runs"

mkdir -p "$LOCAL" "$FIGS"

# Each individual encoder run, plus sota and the new study outputs.
RUNS=(
    ast vggish panns hubert encodec mert clap omar-rq mfcc
    sota fusion_ast_vggish ast_single_task
    human_ceiling source_eval
    psychoacoustic_probe
    crossmodal_ast crossmodal_vggish
    cka_all_encoders
)

echo "[$(date -Is)] fetching summary.json for ${#RUNS[@]} runs from $REMOTE"
for run in "${RUNS[@]}"; do
    target_dir="$LOCAL/$run"
    mkdir -p "$target_dir"
    if rsync -aq "$REMOTE/$run/summary.json" "$target_dir/summary.json" 2>/dev/null; then
        echo "  ok    $run"
    else
        echo "  miss  $run (no summary.json — skipped)"
    fi
done

echo "[$(date -Is)] fetching CKA heatmap PNG"
if rsync -aq "$REMOTE/cka_all_encoders/heatmap.png" "$FIGS/cka_heatmap.png"; then
    echo "  ok    figures/cka_heatmap.png"
else
    echo "  miss  figures/cka_heatmap.png — CKA job has not produced one yet?"
fi

echo "[$(date -Is)] done. local mirror: $LOCAL"
