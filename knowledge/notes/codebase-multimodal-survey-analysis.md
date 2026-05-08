# Codebase — `multimodal-survey-analysis`

- **Path:** `/home/matteo/projects/csc/multimodal-survey-analysis`
- **Pairs with:** Article 1 (Spanio et al., Frontiers 2025) — *cross-cultural follow-up*. The original Italian survey (n=111) is here re-analyzed alongside Japanese (JP), Argentine (ES), and "Other" (English-survey + non-Italian leftovers) cohorts.
- **Type:** Quarto book (R only, 4.5+, renv). Builds HTML and PDF.
- **Status (as of project memory dated 2026-04-28):** paper-ready; mixed-model robustness check landed; renv.lock synced.

## Layout
```
.
├── notebooks/
│   ├── demographics.qmd        # 4-group demographic comparison + pooled overview
│   ├── experiment1.qmd         # Task A — model preference; per-group + between-group + pooled
│   ├── experiment2.qmd         # Task B — perception ratings; ANOVA, factor analysis, mixed-model robustness
│   ├── power_analysis.qmd      # Monte Carlo power analysis
│   ├── discussion.qmd
│   └── references.qmd
├── scripts/
│   ├── load_data.R             # load_all_data() → list of jp/es/it/other/combined; each has task1, task2, pinfo, aov
│   ├── utils.R                 # column constants + adjective groupings + normalize_nationality()
│   ├── dataset.R, harmonize_italian.R, refresh_paper_numbers.R
│   ├── inter_annotator.R       # Pearson agreement metrics
│   ├── mixed_model_helpers.R + robustness_mixed_models.R    # added 2026-04
│   ├── pwa.R                   # standalone power analysis (Rscript scripts/pwa.R --data-path data/jp.csv)
│   ├── cluster_stimuli*.R      # PCA-based stimulus clustering across all/emotion adjectives
│   └── make_paper_figs.R, utils.R
├── data/                       # gitignored CSVs (jp.csv, es.csv, it.csv, en.csv, it_new.csv)
├── results/                    # inter_annotator_pearson_overall.csv + per_group.csv
├── paper/, _book/, _manuscript/
├── arXiv-2503.02823v1/         # local copy of Article 1 source
└── stimuli_pca*.png, score_distributions.png
```

## Core findings already worked out (per `MEMORY.md`)

- **Experiment 1 partial replication.** Fine-tuned MusicGEN preferred in IT and ES, not in JP.
- **Sweet & sour** drive the strongest between-group separation in Task A.
- **Salty is the universal failure mode** — every cohort shifts away from the fine-tuned model on salty prompts. Confirms the Italian-only finding from Article 1 across cultures.
- **Experiment 2: the raw "group" main effect is mostly response style, not perception.** JP participants show higher acquiescence and lower extreme responding. After within-subject z-scoring, raw `group` and `group:prompt` effects vanish, but `group:adjective` and `group:prompt:adjective` *survive* — the cross-cultural signal lives in the *structure* of the prompt-adjective mapping, not the level.
- **Factor solutions diverge across cohorts** with Argentina–Italy showing the weakest Tucker congruence.
- **Mixed-model robustness:** `lmerTest`-based random-intercept LMM preserves the three-way interaction and removes confidence in `group:prompt` → reinforces the structure-not-level framing.

## Statistical methods used

- Within-group: Wilcoxon signed-rank (vs neutral 5).
- Between-group: Mann-Whitney U / Kruskal-Wallis + Dunn's post-hoc.
- ANOVA: Type III SS via `car::Anova`.
- Tukey HSD for prompt × adjective.
- Factor analysis with oblimin rotation; Tucker's congruence between cohort solutions.
- Mixed model: `perceived ~ prompt × adjective + (1|participant)` with `lmerTest`.
- Power: Monte Carlo simulation in `pwa.R` and `power_analysis.qmd`.
- Pearson inter-annotator agreement (saved as CSVs in `results/`).

## Key packages

`tidyverse` (with native `|>`), `psych`, `qqplotr`, `kableExtra`, `broom`, `reshape2`, `ggcorrplot`, `car`, `dunn.test`, `argparser`, `lme4` + `lmerTest`, `furrr`, `vegan`, `gt`.

## Useful for the regressor

- **Inter-annotator Pearson tables** in `results/` are the same spirit as our `inter_rater.py` hardcoded ceiling values. The cross-cultural agreement numbers (and the per-group breakdown) could feed a more nuanced ceiling than a single global Pearson.
- **The response-style finding is a pre-registered warning:** when we evaluate the regressor on subjective ratings, raw cross-source comparisons may hide normalization artifacts. We should report z-score-normalized variants alongside raw.
- **Salty is broken across *every* dataset and *every* cohort.** This is now an empirical fact, not a per-dataset glitch. Frame our salty results in the paper accordingly.
- **The mixed model `(1|subject) + (1|track)`** is a template for handling repeated-measures variability when we run our own listener studies.
- **`scripts/cluster_stimuli*.R`** does PCA-based stimulus clustering across taste/emotion/temperature adjectives — could be a quick visualization of where each FMA-matched track sits in perceptual space.
