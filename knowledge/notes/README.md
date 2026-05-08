# Knowledge notes

Reading notes on the four reference articles in `knowledge/` and on the two sibling code repositories that anchor the broader research line. Built so I can rehydrate the context for `sonic-taste-regressor` without re-reading the originals.

| File | What's in it |
|------|--------------|
| `article-1-multimodal-symphony.md`             | Spanio et al. (2025) — fine-tuning MusicGEN on a taste-augmented dataset (taste→music generation). Italian cohort. |
| `article-2-controllable-mood-retrieval.md`     | Wilkins et al. (ICASSP 2026) — mood-guided embedding *transformation* with a triplet/cosine/cosBCE loss on MULE embeddings. |
| `article-3-music-flavor-correspondences.md`    | Spanio, Frezzato, Rodà (SMC 2026) — transfer from human-annotated to FMA-synthetic labels + perceptual validation of FoodDB→target vectors. |
| `article-4-functional-sounds-fbmux.md`         | Frommholz et al. (TISMIR 2026) — GMM/LDA topics + RF for predicting 19 perceptual dimensions of UX sounds. Strong methodology for small-N / high-ambiguity. |
| `codebase-music-flavor-analysis.md`            | Companion code for article 3 (Quarto book, Python + R). |
| `codebase-multimodal-survey-analysis.md`       | Cross-cultural follow-up to article 1 (JP, ES, IT, Other cohorts; R + Quarto). |
| `research-timeline.md`                         | Timeline + cross-cutting synthesis + concrete ideas for the regressor. |

The articles and the two sibling repos chart a single research line — *can we model taste/flavor with audio, and can audio reciprocally evoke taste?* — that the current `sonic-taste-regressor` slots into as the encoder-ablation half of that loop.
