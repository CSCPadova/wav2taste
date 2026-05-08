# CLAUDE.md

Project-specific notes for working in this repo. Read this first; don't repeat investigation that's already captured here.

## What this project is

Modular ablation suite for predicting **5 taste ratings** (`sweet`, `bitter`, `salty`, `sour`, `spicy`) from audio. The data lives in the **private** Hugging Face dataset `csc-unipd/norm-sonic-seasoning`, produced by the sibling project at `../flavor_dataset/`. If you need to regenerate or understand the dataset, look there — don't re-derive its schema from this codebase.

The architecture is intentionally simple: `audio → swappable encoder → MLP head → sigmoid → 5 outputs`. The encoder is the variable; everything else is fixed.

A second layer on top of that core (`study.py`, `analysis.py`, `probes.py`, `cka.py`, `synthesis.py`, `inter_rater.py`) drives the paper's analyses — fusion, k-fold, head/layer ablations, saliency, CKA, psychoacoustic probes, crossmodal verification, human-ceiling. Subcommands of `sonic-taste-study` are documented in `README.md`.

## Hard constraints — don't change these without asking

- **`TARGETS` order is load-bearing.** It's `("sweet", "bitter", "salty", "sour", "spicy")` in `constants.py`. Saved checkpoints index outputs by position; reordering silently breaks every existing run.
- **One model, 5 outputs.** Multi-task with masked MSE — not five separate regressors. This is a deliberate choice driven by small N (~270 train rows) and strong cross-target correlations. Don't refactor toward per-target models without flagging it. (Exception: `sota.py` loads five external `csc-unipd/ast-finetuned-{taste}` repos as a *reference baseline* to compare against — these aren't trained here, just evaluated.)
- **`transformers` is pinned `>=4.50,<5`** because `omar-rq` requires it. Don't bump it. If you remove omar-rq, you can lift the ceiling.
- **The HF dataset already has a `split` column.** Use it via `TasteDataset(split=...)`. Do not re-split; the splits were chosen carefully (valentina entire → test, 5/prompt of tasty-musicgen → test, brayan stratified by spicy-coverage). See `../flavor_dataset/unified/README.md`.

## Running things

```bash
uv sync                                   # install
huggingface-cli login                     # dataset is private
uv run sonic-taste-cache --encoder <name> # one-time per encoder
uv run sonic-taste-train --encoder <name>
uv run sonic-taste-eval  --checkpoint runs/<name>/best.pt
uv run sonic-taste-sota                   # paper baseline: 5 separate AST regressors
uv run sonic-taste-compare                # paper-ready comparison table from runs/*
uv run sonic-taste-study <subcommand>     # paper studies (fusion, kfold, cka, saliency, …); see README.md
```

Default workflow uses **frozen encoders + on-disk embedding cache**. That's what makes ablations fast (seconds per run after the cache is built). For full fine-tuning: `--no-cache --no-freeze`.

Cache lives at `~/.cache/sonic-taste-regressor/<encoder>/`.

To run jobs on the SLURM cluster, see `SLURM.md`. Create SLURM scripts in a folder called `slurm/` in this repo. The slurm script files should have a `.sh` extension and should be named descriptively, for example `train_clap.sh` or `eval_mert.sh`. Always ask before running a command on the cluster, and do not run scripts directly on the cluster, always submit them as jobs using `sbatch` or `srun`. Do not cancel, stop or modify any previous jobs that is not yours.

## Adding an encoder

The whole point of the project. Steps:

1. New file `src/sonic_taste_regressor/encoders/<name>.py` with a class that subclasses `AudioEncoder` and is decorated `@register("<name>")`. The class must expose `embedding_dim`, `sample_rate`, and a `forward(waveform: Tensor) -> Tensor` returning `(B, embedding_dim)`. Pooling is the encoder's responsibility — the head expects one vector per clip.
2. Add `_try_import("sonic_taste_regressor.encoders.<name>")` to `encoders/__init__.py` so the registry picks it up.
3. The new name is now valid for `--encoder <name>` everywhere.

Wrap optional heavy deps in `try/except ImportError` at the top of the file (see `omar_rq.py`) so a missing package degrades gracefully instead of breaking the whole registry.

## Encoders currently registered

`mfcc` (DSP baseline, no pretraining), `clap`, `mert`, `ast`, `encodec`, `vggish`, `hubert` (speech-SSL control), `panns` (CNN14, AudioSet), `omar-rq`. The `mfcc` baseline is the ablation floor — any learned encoder that doesn't beat it is broken.

## Things that are tempting but wrong

- **Don't impute missing ratings.** The masked loss is the right answer. Imputing would teach the model to predict the imputed value.
- **Don't average metrics across targets into one number.** Per-target N is uneven (`spicy` has ~46 train rows vs `sweet`'s 204). Always read the per-column table.
- **Don't shuffle the test set into train/val.** It contains all 20 valentina rows as a real-music generalization probe; mixing it back in defeats the point.
- **Don't add `hot`/`cold`/emotional columns to `TARGETS`.** Project scope is the 5 tastes only. The dataset carries those columns, but this regressor ignores them.

## Repo layout

```
src/sonic_taste_regressor/
├── constants.py          # TARGETS, DATASET_ID — single source of truth
├── data.py               # HF dataset → (audio, target, mask)
├── losses.py             # masked_mse, weighted variant, freq_balanced_weights
├── metrics.py            # per-column Pearson r / MAE / RMSE
├── model.py              # TasteRegressor: encoder + MLP + sigmoid
├── analysis.py           # PredictionBundle, bootstrap CIs, source-stratified metrics
├── inter_rater.py        # hard-coded human-ceiling agreements per source/taste
├── probes.py             # Ridge probes: embeddings → psychoacoustic features
├── cka.py                # linear CKA similarity between encoder pairs
├── synthesis.py          # synthetic stimuli for crossmodal verification
├── cache.py              # precompute frozen embeddings (CLI)
├── train.py              # train head (CLI)
├── eval.py               # evaluate checkpoint (CLI)
├── sota.py               # 5 per-taste AST regressors as paper baseline (CLI)
├── compare.py            # aggregate runs/*/summary.json → md+tex table (CLI)
├── study.py              # paper studies dispatcher (CLI, many subcommands)
└── encoders/             # one file per encoder; registered via @register
```

The repo also has `paper/` (LaTeX manuscript + `make_figures.py` + `fetch_runs.sh`) and `pearson/` (per-source inter-rater rating tables consumed by `inter_rater.py`).

## Sibling project

`../flavor_dataset/` builds and uploads the HF dataset. If a question is about the data (sources, normalization, splits, audio format), the answer is there — most likely in its `unified/README.md` or `build_dataset.py`.
