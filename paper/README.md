# Paper Draft

This folder contains a paper skeleton organized around the experiments implemented in the repository.

Files:

- `main.tex`: top-level manuscript entry point.
- `sections/*.tex`: introduction, related work, methodology, experiments, results, conclusion.

The draft is intentionally conservative on citations. It does not invent bibliographic entries. Add the actual references once you decide which prior work to cite.

Suggested workflow:

1. Run the base comparison and refresh `runs/comparison.tex`.
2. Run the new study commands in `sonic-taste-study`.
3. Export prediction bundles from checkpoints and from the fixed SOTA baseline.
4. Copy the generated tables or their summaries into the relevant paper sections.

Minimal command set for the strengthened study:

```bash
uv run sonic-taste-study seed-sweep  --encoder ast --output-dir runs/ast_seed_sweep
uv run sonic-taste-study single-task --encoder ast --output-dir runs/ast_single_task
uv run sonic-taste-study adaptation  --encoders ast --output-dir runs/adaptation_study
uv run sonic-taste-study fusion      --encoders ast vggish --output-dir runs/fusion_ast_vggish
uv run sonic-taste-study imbalance   --encoders clap omar-rq --output-dir runs/imbalance_study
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

Suggested final story for the paper:

1. Sensory-gap benchmark: taste is a missing but measurable axis in multimodal audio understanding.
2. Low-resource transfer: frozen and lightly adapted pretrained audio encoders can transfer human perceptual taste structure.
3. Robustness and failure analysis: domain shift, sparse supervision, and representation mismatch matter as much as the top-line score.