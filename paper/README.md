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

1. Model search, not leaderboarding: use the frozen sweep to narrow the candidate set, then identify the best single-backbone model and the best overall fused model.
2. Source-aware generalization: interpret every gain relative to human ceiling and source-specific label noise, not just the mixed test average.
3. Mechanism and limits: explain which acoustic cues transfer, which taste relations are learnable under the current supervision, and where the models still fail.