# Codebase — `music-flavor-analysis`

- **Path:** `/home/matteo/projects/csc/music-flavor-analysis`
- **Pairs with:** Article 3 (Spanio, Frezzato, Rodà — SMC 2026)
- **Type:** Quarto book (Python + R), `_quarto.yml`. Renders to `_output/`. CI auto-deploys to GitHub Pages.
- **Data location:** files under `data/`, mirrored on Zenodo (`10.5281/zenodo.19259231`).
- **Companion paper repo:** none — paper is in `knowledge/arXiv-2604.10632v1/`.

## Layout
```
.
├── notebooks/
│   ├── 01-cross-modal-analysis.qmd     # Python  — Experiment 1: transfer audit
│   ├── 02-taste-vectors.qmd            # Python  — FoodDB → FART → 20 target vectors
│   ├── 03-power-analysis.qmd           # R       — simulation power for the LMM
│   └── 04-perceptual-experiment.qmd    # R       — Experiment 2: 49-participant validation
├── data/
│   ├── data.csv                        # Raw participant ratings (long)
│   ├── target_vectors.xlsx             # 5-D taste targets for the 20 tracks
│   ├── small_processed.csv             # 257 human-annotated tracks
│   ├── train_processed.csv             # FMA train ~44 K segments (AST labels)
│   ├── validation_processed.csv        # FMA val ~5 K segments
│   ├── genres.csv                      # FMA genre taxonomy
│   ├── food_taste_vectors.csv          # 992 foods × 6 dims (sweet/bitter/sour/salty/spicy/umami)
│   ├── foodb_compound_fart_classifications.json   # ~70 K compounds
│   ├── nutrients_flavor.json           # 37 nutrient→taste mappings
│   └── foodb_foods.csv
├── _quarto.yml
├── pyproject.toml + uv.lock            # Python (3.12+, uv)
├── renv.lock                           # R (4.5+, renv)
└── stimuli/, zenodo/, references.bib
```

## What each notebook does

1. **`01-cross-modal-analysis.qmd`** — Loads `small_processed.csv` and `train_processed.csv`/`validation_processed.csv`. Computes:
   - Spearman audio×flavor correlation matrices per corpus → cross-corpus Spearman of profiles → Table 1 of the paper.
   - Bootstrap RF feature importance (30 iter / 30 trees / depth 8; FMA subsampled to 5 K).
   - Parallel analysis + CCA (full-data fit, descriptive only).
   - Genre/mood/free-text probes: Kruskal-Wallis + Dunn (Bonferroni); mood-tag effect sizes; TF-IDF + K-means.
2. **`02-taste-vectors.qmd`** — Documents the FoodDB→FART→target-vector pipeline:
   - Compound concentrations × FART probabilities × log weighting (Weber–Fechner).
   - Nutrient-taste augmentation with 37 hand-curated mappings.
   - $\alpha/\beta$ sweep on Calinski–Harabasz + per-taste spread → optimum 0.4.
   - Umami merged into salty (Pearson > 0.8 in FoodDB).
   - 20 final target vectors (Fig. 2 in the paper).
3. **`03-power-analysis.qmd`** — Simulation power for the LMM `perceived ~ target + (1|subject) + (1|track)` using `furrr` for parallel sims. Power-vs-N curve and variance-sensitivity heatmap. Pre-registered N=30 for power 0.80; achieved N=49 → ≈0.95.
4. **`04-perceptual-experiment.qmd`** — Loads `data.csv` + `target_vectors.xlsx`. Pipeline:
   - z-score normalization per dimension, aggregate into mean perceived vector per track.
   - Permutation test (10 K iter) on mean Euclidean distance.
   - Mantel test on the 20×20 distance matrices.
   - Procrustes / PROTEST.
   - PCA + heatmap of perceived vs target (Fig. 4 in the paper).

## Key packages

- **Python:** pandas, scikit-learn, scipy, matplotlib, seaborn, umap-learn.
- **R:** tidyverse, janitor, readxl, gt, vegan (Mantel/Procrustes), lme4 + lmerTest, furrr.

## Useful for the regressor

- `food_taste_vectors.csv` (992 foods × 6 dims) is a *ready-made retrieval target bank* for sonic-seasoning queries.
- `train_processed.csv` + `validation_processed.csv` are *the same FMA AST-labeled segments that feed `csc-unipd/norm-sonic-seasoning`* — already feature-extracted (92-D librosa features), if we ever want to skip our own audio path.
- The Mantel + Procrustes + permutation-test machinery in `04-perceptual-experiment.qmd` is directly adaptable for evaluating *the regressor's* predicted vs ground-truth taste vectors at the per-stimulus level.
- The power-analysis notebook is a template — if we want to design a follow-up listener study to validate the regressor's predictions, we can clone the structure.
- The aggregation formula and $\alpha/\beta=0.4$ optimum is reusable when constructing food-derived targets from any new chemistry source.
