# Reproducing the paper

Every result in *Taste-aware music retrieval from audio embeddings* (CBMI 2026) comes
from the `wav2taste` CLI on the private [`csc-unipd/sonic-seasoning`](https://huggingface.co/datasets/csc-unipd/sonic-seasoning)
dataset. This file lists the exact commands, cluster-agnostic — the paper was produced on
a SLURM cluster, but nothing here needs one. Run each block on any machine with a GPU (CPU
works too; slower).

The commands were distilled from the original per-job cluster scripts; the only changes are
dropping SLURM/NFS wrappers and writing to a local `runs/` (the cluster used a shared path).

## Setup

```bash
uv sync                    # or: pip install git+https://github.com/CSCPadova/wav2taste
huggingface-cli login      # the dataset is private (or: export HF_TOKEN=...)
```

Prefix any command with `uv run` if you use the repo checkout rather than an installed
package (e.g. `uv run wav2taste train ...`). Embeddings cache to `~/.cache/wav2taste/`.

Determinism: single-run jobs use seed `42` (the default); stability sweeps use seeds
`{11, 22, 33, 44, 55}`. The MULE head is trained at seed `11` (see below).

## 1. Cache frozen-encoder embeddings (one-time per encoder)

```bash
for ENC in mfcc clap mert ast encodec vggish hubert panns omar-rq mule; do
    wav2taste cache --encoder "$ENC" --batch-size 4 --max-seconds 15.0
done
```

## 2. Core encoder table + SOTA baseline  →  Table 1

Train one multi-task head per encoder (50 epochs), plus the five-regressor AST baseline:

```bash
for ENC in mfcc clap mert ast encodec vggish hubert panns omar-rq; do
    wav2taste train --encoder "$ENC" --output-dir "runs/$ENC" --epochs 50
done

# MULE uses explicit hyperparameters (torch port, mule-torch >= 0.2.0):
wav2taste train --encoder mule --output-dir runs/mule \
    --epochs 50 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 \
    --hidden 256 --dropout 0.2 --seed 11

# Reference baseline: five external csc-unipd/ast-finetuned-{taste} regressors.
wav2taste sota --output-dir runs/sota \
    --save-predictions runs/sota/test_predictions.npz --label sota
```

Aggregate into the paper table:

```bash
wav2taste compare \
    --order sota mfcc clap mert ast encodec vggish hubert panns omar-rq \
    --output runs/comparison.md --latex runs/comparison.tex
```

## 3. Export per-model test predictions

Downstream studies (source-eval, significance, human-ceiling, permutation, retrieval)
consume saved prediction files. Export one per checkpoint:

```bash
for MODEL in ast vggish mule fusion_ast_vggish fusion_ast+vggish+mule ast_single_task; do
    wav2taste eval --checkpoint "runs/$MODEL/best.pt" \
        --save-predictions "runs/$MODEL/test_predictions.npz" --label "$MODEL"
done
```

## 4. Fusion heads  →  Table 1 (fusion rows), Table 2 (ablation)

```bash
wav2taste study fusion --encoders ast vggish --output-dir runs/fusion_ast_vggish

for PAIR in "ast mule" "vggish mule" "ast vggish mule" "clap mule" "clap ast vggish mule"; do
    TAG=$(echo "$PAIR" | tr ' ' '+')
    wav2taste study fusion --encoders $PAIR --output-dir "runs/fusion_$TAG"
done
```

## 5. Ablations & analyses

```bash
# Multi-task vs. single-task (Table 2)
wav2taste study single-task --encoder ast --output-dir runs/ast_single_task

# Frozen / LoRA / full fine-tuning (needs a GPU: --device cuda)
wav2taste study adaptation --encoders ast --output-dir runs/adaptation_study --device cuda

# Sparse-target (imbalance) failure modes
wav2taste study imbalance --encoders clap omar-rq --output-dir runs/imbalance_study

# Seed-stability sweep
for ENC in ast vggish; do
    wav2taste study seed-sweep --encoder "$ENC" \
        --seeds 11 22 33 44 55 --output-dir "runs/${ENC}_seed_sweep"
done

# k-fold CV (test held out)
for ENC in ast vggish; do
    wav2taste study kfold --encoder "$ENC" --folds 5 --kfold-seed 42 \
        --output-dir "runs/${ENC}_kfold"
done
```

## 6. Significance, source shift, human ceiling  →  Table 3

```bash
wav2taste study significance \
    --first runs/ast/test_predictions.npz --second runs/sota/test_predictions.npz \
    --first-label ast --second-label sota --output-dir runs/significance_ast_vs_sota

wav2taste study source-eval \
    --predictions runs/ast/test_predictions.npz runs/vggish/test_predictions.npz \
        runs/mule/test_predictions.npz runs/sota/test_predictions.npz \
        runs/fusion_ast_vggish/test_predictions.npz \
        runs/fusion_ast+vggish+mule/test_predictions.npz \
        runs/ast_single_task/test_predictions.npz \
    --labels ast vggish mule sota fusion_ast_vggish fusion_ast_vggish_mule ast_single_task \
    --output-dir runs/source_eval_with_mule

wav2taste study human-ceiling \
    --predictions runs/ast/test_predictions.npz runs/vggish/test_predictions.npz \
        runs/sota/test_predictions.npz runs/fusion_ast_vggish/test_predictions.npz \
    --labels ast vggish sota fusion --output-dir runs/human_ceiling

wav2taste study permutation-test --predictions runs/fusion_ast_vggish/test_predictions.npz \
    --n-permutations 1000 --seed 42 --output-dir runs/permutation_fusion
```

## 7. Retrieval  →  retrieval tables

```bash
# Single/pair head:
wav2taste study retrieval --predictions runs/fusion_ast_vggish/test_predictions.npz \
    --query dessert dark-chocolate umami-savory citrus chili-burn \
    --k 5 10 20 --output-dir runs/retrieval

# Triple fusion:
wav2taste study retrieval --predictions runs/fusion_ast+vggish+mule/test_predictions.npz \
    --query dessert dark-chocolate umami-savory citrus chili-burn \
    --k 5 10 20 --output-dir runs/retrieval_fusion_ast_vggish_mule
```

## 8. Representation geometry & mechanism  →  CKA heatmap, Fig F7, mechanism table

```bash
# Linear CKA across all encoders (heatmap)
wav2taste study cka --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc mule \
    --split test --output-dir runs/cka_all_encoders_with_mule

# Psychoacoustic ridge probes (Fig F7)
wav2taste study psychoacoustic-probe \
    --encoders ast vggish panns hubert encodec mert clap omar-rq mfcc mule \
    --feature-sr 16000 --max-seconds 15.0 --alpha 1.0 --n-splits 5 \
    --splits train val test --output-dir runs/psychoacoustic_probe

# Audio-band knockout (mechanism table) — per encoder checkpoint
wav2taste study audio-band-knockout --encoder mule --checkpoint runs/mule/best.pt \
    --split test --max-seconds 15.0 --n-items 40 --n-bands 8 \
    --output-dir runs/mule_audio_band_knockout

# Integrated-gradients saliency (AST mel-spec) + crossmodal verification
wav2taste study saliency --checkpoint runs/ast/best.pt --split test \
    --max-seconds 10.24 --n-items 40 --steps 50 --output-dir runs/saliency_ast
wav2taste study crossmodal-verify --checkpoint runs/ast/best.pt --output-dir runs/crossmodal_ast
```

Each command writes `runs/<name>/summary.json` + `runs/<name>/report.md`. Run
`wav2taste study <subcommand> --help` for the full argument list.
