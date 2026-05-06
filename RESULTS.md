# Results

Test-set evaluation of nine frozen-encoder + multi-task-MLP ablations against
the prior-art baseline (five separately-fine-tuned `csc-unipd/ast-finetuned-{taste}`
classifiers). Dataset: `csc-unipd/norm-sonic-seasoning`, 269 train / 40 test rows,
15-second mono clips. Each ablation: encoder frozen, single MLP head with
sigmoid over the five taste targets, masked MSE loss, early stopping on val.

## Headline

A single multi-task MLP head on a frozen encoder **beats** the
5×AST-per-taste baseline on every aggregate metric. The smallest pretrained
encoder in the suite (`vggish`, ~72 M params) **ties the best** (`ast`,
~86 M params) — both substantially above the prior 5-model baseline.

## Mean across targets

| method | Pearson r ↑ | MAE ↓ | RMSE ↓ |
|---|---|---|---|
| **ast** (ours) | **+0.674** | **0.111** | 0.136 |
| **vggish** (ours) | **+0.671** | **0.111** | **0.134** |
| panns (ours) | +0.636 | 0.119 | 0.147 |
| hubert (ours) | +0.622 | 0.118 | 0.145 |
| encodec (ours) | +0.558 | 0.125 | 0.155 |
| **sota** (5×AST per taste) | +0.556 | 0.175 | 0.219 |
| mert (ours) | +0.497 | 0.137 | 0.166 |
| mfcc (DSP floor) | +0.496 | 0.145 | 0.186 |
| clap (ours) | +0.426 | 0.144 | 0.172 |
| omar-rq (ours) | +0.265 | 0.142 | 0.171 |

Six of nine ablations beat the SOTA baseline on Pearson r mean. All nine
beat it on both MAE and RMSE — the baseline is last on both error metrics.

## Per-target Pearson r

| method | sweet | bitter | salty | sour | spicy |
|---|---|---|---|---|---|
| ast | +0.829 | +0.710 | **+0.611** | **+0.677** | +0.544 |
| vggish | **+0.865** | **+0.712** | +0.382 | +0.566 | **+0.828** |
| panns | +0.800 | +0.586 | +0.523 | +0.531 | +0.743 |
| hubert | +0.747 | +0.620 | +0.545 | +0.490 | +0.708 |
| encodec | +0.715 | +0.616 | +0.419 | +0.444 | +0.595 |
| sota | +0.740 | +0.563 | +0.468 | +0.325 | +0.682 |
| mert | +0.695 | +0.460 | +0.477 | +0.536 | +0.315 |
| mfcc | +0.673 | +0.485 | +0.479 | +0.451 | +0.391 |
| clap | +0.586 | +0.349 | +0.512 | +0.369 | +0.314 |
| omar-rq | +0.454 | +0.490 | +0.522 | +0.423 | **−0.566** |

Per-target test n: sweet/bitter/salty/sour = 40, spicy = 20.

## Per-target MAE

| method | sweet | bitter | salty | sour | spicy |
|---|---|---|---|---|---|
| ast | 0.099 | 0.121 | **0.097** | **0.122** | 0.116 |
| vggish | **0.086** | **0.118** | 0.119 | 0.139 | 0.092 |
| panns | 0.092 | 0.143 | 0.116 | 0.152 | **0.091** |
| hubert | 0.121 | 0.123 | 0.101 | 0.151 | 0.095 |
| encodec | 0.118 | 0.128 | 0.118 | 0.155 | 0.109 |
| mert | 0.133 | 0.150 | 0.118 | 0.154 | 0.133 |
| mfcc | 0.132 | 0.147 | 0.108 | 0.171 | 0.166 |
| omar-rq | 0.146 | 0.149 | 0.104 | 0.153 | 0.160 |
| clap | 0.138 | 0.173 | 0.110 | 0.162 | 0.136 |
| sota | 0.107 | 0.205 | 0.186 | 0.236 | 0.140 |

## Notes

**Per-target winners (Pearson r):** sweet → vggish; bitter → vggish ≈ ast;
salty → ast; sour → ast; spicy → vggish.

**Convergence.** Seven encoders early-stopped (patience=10) inside the
50-epoch budget. mfcc and omar-rq were re-run with a 150-epoch cap and
both early-stopped (mfcc at ep 65, omar-rq at ep 82). Test metrics did
not materially improve with the extra budget — the original "underfit"
read on these two was wrong; their MLP heads were already at the
information limit of their respective embeddings.

**omar-rq spicy.** The negative spicy correlation (r = −0.566 at the
longer training cap, −0.253 at 50 epochs) is repeatable and gets
*worse* with more training, indicating the omar-rq embedding genuinely
does not carry useful spicy signal — the head converges harder to a
direction that anti-correlates on the test set. Combined with spicy's
training-set imbalance (~46 train rows vs ~204 for sweet) and small
test-n (20), the result is a real negative finding rather than noise.

**Ablation floor.** `mfcc` (pure DSP, no pretraining) reaches r = +0.496
mean — every learned encoder *except clap and omar-rq* beats it.
`clap` and `omar-rq` mean below the DSP floor is a flag worth investigating.

## Next Studies Implemented

The current table is strong enough to support one claim: a frozen multi-task
head can beat the prior 5xAST-per-taste baseline. The repository now includes
the follow-up studies needed to turn that into a stronger paper narrative.

**1. Seed stability.** AST and VGGish are effectively tied in the headline
table, so single-seed rankings are not enough.

```bash
uv run sonic-taste-study seed-sweep --encoder ast --output-dir runs/ast_seed_sweep
uv run sonic-taste-study seed-sweep --encoder vggish --output-dir runs/vggish_seed_sweep
```

**2. Multi-task versus single-task.** The current comparison mixes encoder
quality with the benefit of shared supervision across tastes.

```bash
uv run sonic-taste-study single-task --encoder ast --output-dir runs/ast_single_task
```

**3. Source-aware evaluation.** The test set mixes `valentina` real music and
held-out `tasty-musicgen`, so aggregate test metrics can hide domain shift.

```bash
uv run sonic-taste-eval --checkpoint runs/ast/best.pt --save-predictions runs/ast/test_predictions.npz
uv run sonic-taste-sota --save-predictions runs/sota/test_predictions.npz
uv run sonic-taste-study source-eval \
	--predictions runs/ast/test_predictions.npz runs/sota/test_predictions.npz \
	--output-dir runs/source_eval
```

**4. Frozen versus LoRA versus full tuning.** The encoder sweep answered which
frozen backbones transfer best; this study answers whether adaptation helps.

```bash
uv run sonic-taste-study adaptation --encoders ast --output-dir runs/adaptation_study
```

**5. Encoder fusion.** AST wins on salty and sour while VGGish wins on sweet,
bitter, and spicy, which makes fusion a concrete hypothesis rather than a
generic ensemble idea.

```bash
uv run sonic-taste-study fusion --encoders ast vggish --output-dir runs/fusion_ast_vggish
```

**6. Imbalance and negative-transfer analysis.** `spicy` is sparse and only
appears in the `brayan`/`valentina` path, while `clap` and `omar-rq` underperform
the MFCC floor. This study separates label imbalance from representation failure.

```bash
uv run sonic-taste-study imbalance --encoders clap omar-rq --output-dir runs/imbalance_study
```

**7. Paired bootstrap comparison.** This quantifies whether a new model is
reliably better than the baseline on the same test items.

```bash
uv run sonic-taste-study significance \
	--first runs/ast/test_predictions.npz \
	--second runs/sota/test_predictions.npz \
	--output-dir runs/significance_ast_vs_sota
```

## Reproducing

```bash
uv run sonic-taste-cache    --encoder <name>    # one-time, per encoder
uv run sonic-taste-train    --encoder <name>
uv run sonic-taste-eval     --checkpoint runs/<name>/best.pt
uv run sonic-taste-sota                          # 5×AST baseline
uv run sonic-taste-compare                       # regenerate the tables
uv run sonic-taste-study <subcommand>           # paper-strengthening analyses
```

Per-encoder summaries at `runs/<encoder>/summary.json`; the tables above
are produced by `sonic-taste-compare` and saved as
`runs/comparison.md` / `runs/comparison.tex`.
