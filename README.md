# sonic-taste-regressor

Train regressors that predict the five taste ratings (`sweet`, `bitter`, `salty`, `sour`, `spicy`) from an audio clip, using the [`csc-unipd/norm-sonic-seasoning`](https://huggingface.co/datasets/csc-unipd/norm-sonic-seasoning) dataset (private — needs HF auth).

The whole project is built around **swappable audio encoders** so you can run ablations with one CLI flag.

## Architecture

```
audio (.wav)  -->  encoder  -->  embedding (D)  -->  MLP head  -->  sigmoid  -->  ŷ ∈ [0, 1]^5
                   ^^^^^^^                            ^^^^^^^^
                   pluggable                          fixed (small MLP)
```

- **One model, five outputs** (multi-task). Five independent regressors would throw away the strong correlations between tastes (`sweet`/`bitter`, `sweet`/`sour`).
- **Masked MSE** ignores cells where a row didn't get a rating for that taste.
- **Frozen encoders** are the default for ablation runs — we vary the encoder, not its training dynamics. Pass `--no-freeze --no-cache` to fine-tune end-to-end.

## Encoders shipped in the registry

| name        | model                                                 | SR     | embedding |
|-------------|-------------------------------------------------------|-------:|----------:|
| `mfcc`      | hand-crafted MFCC mean+std (no pretraining; baseline) | 22 050 |        80 |
| `clap`      | `laion/clap-htsat-unfused`                            | 48 000 |       768 |
| `mert`      | `m-a-p/MERT-v1-95M`                                   | 24 000 |       768 |
| `ast`       | `MIT/ast-finetuned-audioset-10-10-0.4593`             | 16 000 |       768 |
| `encodec`   | `facebook/encodec_24khz` (pre-quantization latent)    | 24 000 |       128 |
| `vggish`    | Google VGGish (AudioSet, via `torchvggish`)           | 16 000 |       128 |
| `hubert`    | `facebook/hubert-base-ls960` (speech SSL — control)   | 16 000 |       768 |
| `panns`     | PANNs CNN14 (AudioSet, via `panns-inference`)         | 32 000 |     2 048 |
| `omar-rq`   | `mtg-upf/omar-rq-multifeature-25hz-fsq` (layer 6)     | 16 000 |       768 |

(Numbers are nominal — actual `embedding_dim` is read from the model at construction.)

## Setup

```bash
# 1. install
uv sync

# 2. authenticate to Hugging Face (the dataset is private)
huggingface-cli login    # or:  export HF_TOKEN=...
```

## Quickstart

```bash
# Precompute frozen-encoder embeddings (one-time per encoder).
uv run sonic-taste-cache --encoder clap

# Train the head (fast — only the small MLP gets gradients).
uv run sonic-taste-train --encoder clap --epochs 100

# Evaluate the saved checkpoint on test.
uv run sonic-taste-eval --checkpoint runs/clap/best.pt --split test
```

## Running an ablation sweep

```bash
for ENC in mfcc clap mert ast encodec vggish hubert panns omar-rq; do
    uv run sonic-taste-cache --encoder "$ENC"
    uv run sonic-taste-train --encoder "$ENC" --output-dir "runs/$ENC"
done
```

Each run drops a `runs/<encoder>/summary.json` containing per-target Pearson r / MAE / RMSE on val and test. Compare across encoders by reading those files.

## Paper baseline: per-taste SOTA AST regressors

To anchor the ablation against published reference models, a fifth-of-its-kind baseline runs **five** fine-tuned AST regressors — one per taste — at `csc-unipd/ast-finetuned-{sweet,bitter,salty,sour,spicy}`. Each repo is a single-output `ASTForAudioClassification` (`num_labels=1`) trained as a regressor for one taste dimension. Outputs are concatenated in `TARGETS` order so the result drops into the comparison table next to the multi-task heads in `runs/`.

```bash
uv run sonic-taste-sota --split test --output-dir runs/sota
```

This shares one feature-extraction pass across the five heads and writes `runs/sota/summary.json` with the same `test_metrics` shape as a training run.

## Paper-ready comparison table

After training the encoders and running the SOTA baseline, aggregate every `runs/*/summary.json` into a single side-by-side table:

```bash
uv run sonic-taste-compare \
    --order sota mfcc clap mert ast encodec vggish hubert panns omar-rq \
    --output runs/comparison.md \
    --latex  runs/comparison.tex
```

This emits one Markdown and one LaTeX block per metric (Pearson r, MAE, RMSE) with the best entry per column bolded — drop-in for the experiments section of a paper.

End-to-end:

```bash
for ENC in mfcc clap mert ast encodec vggish hubert panns omar-rq; do
    uv run sonic-taste-cache --encoder "$ENC"
    uv run sonic-taste-train --encoder "$ENC" --output-dir "runs/$ENC"
done
uv run sonic-taste-sota --output-dir runs/sota
uv run sonic-taste-compare --order sota mfcc clap mert ast encodec vggish hubert panns omar-rq
```

## Paper-strengthening studies

The base encoder table is only the first step. The repository also ships a
study CLI for the follow-up analyses needed for a stronger paper narrative.

```bash
# Stability: repeated seeds for one encoder / training regime.
uv run sonic-taste-study seed-sweep --encoder ast --output-dir runs/ast_seed_sweep

# Isolate the benefit of multi-task learning.
uv run sonic-taste-study single-task --encoder ast --output-dir runs/ast_single_task

# Compare frozen, LoRA, and full tuning.
uv run sonic-taste-study adaptation --encoders ast --output-dir runs/adaptation_study

# Fuse complementary encoders on cached embeddings.
uv run sonic-taste-study fusion --encoders ast vggish --output-dir runs/fusion_ast_vggish

# Probe sparse-target failure modes.
uv run sonic-taste-study imbalance --encoders clap omar-rq --output-dir runs/imbalance_study
```

To analyze source shift or run paired significance tests, first export raw
predictions from any checkpoint or from the SOTA baseline:

```bash
uv run sonic-taste-eval --checkpoint runs/ast/best.pt --save-predictions runs/ast/test_predictions.npz
uv run sonic-taste-sota --save-predictions runs/sota/test_predictions.npz

uv run sonic-taste-study source-eval \
    --predictions runs/ast/test_predictions.npz runs/sota/test_predictions.npz \
    --output-dir runs/source_eval

uv run sonic-taste-study significance \
    --first runs/ast/test_predictions.npz \
    --second runs/sota/test_predictions.npz \
    --output-dir runs/significance_ast_vs_sota
```

## Adding a new encoder

1. Create `src/sonic_taste_regressor/encoders/myenc.py`:

   ```python
   from torch import Tensor
   from sonic_taste_regressor.encoders.base import AudioEncoder
   from sonic_taste_regressor.encoders.registry import register

   @register("myenc")
   class MyEncoder(AudioEncoder):
       def __init__(self, ...):
           super().__init__()
           ...
       @property
       def embedding_dim(self) -> int: return ...
       @property
       def sample_rate(self) -> int: return ...
       def forward(self, waveform: Tensor) -> Tensor: ...
   ```

2. Add an import in `encoders/__init__.py` (inside the `_try_import` block).
3. Run `uv run sonic-taste-cache --encoder myenc` and you're set.

## Handling missing ratings

The dataset is partially-rated: ~257 brayan rows lack `hot/cold/emotions`, only 78 rows have `spicy`, etc. The training loop uses **masked MSE**, so each row contributes loss only on the columns it was actually rated on. No imputation, no row dropping.

If a target is much sparser than the others (`spicy` has ~4× fewer training rows than `sweet`), pass `--balance-targets` to upweight it inversely to its coverage. By default this is off — start without it and turn it on if `spicy` Pearson r lags far behind the other tastes.

## Project layout

```
src/sonic_taste_regressor/
├── __init__.py
├── constants.py          # TARGETS, DATASET_ID
├── data.py               # HF dataset -> (audio, target, mask) tensors
├── losses.py             # masked_mse, weighted_masked_mse, freq_balanced_weights
├── metrics.py            # per-column Pearson r / MAE / RMSE
├── model.py              # TasteRegressor: encoder + MLP head + sigmoid
├── cache.py              # precompute frozen-encoder embeddings to disk
├── train.py              # CLI: train the head (uses cache by default)
├── eval.py               # CLI: evaluate a saved checkpoint
└── encoders/
    ├── __init__.py       # registry assembly + lazy imports
    ├── base.py           # AudioEncoder ABC
    ├── registry.py       # @register decorator + build_encoder()
    ├── mfcc.py
    ├── clap.py
    ├── mert.py
    ├── ast_encoder.py
    ├── encodec.py
    ├── vggish.py
    ├── hubert.py
    ├── panns.py
    └── omar_rq.py
```
