# Article 3 — Multimodal Dataset Normalization and Perceptual Validation for Music–Taste Correspondences

- **Authors:** Spanio, Frezzato, Rodà (University of Padova)
- **Source:** arXiv:2604.10632v1; SMC 2026 submission
- **Local path:** `knowledge/arXiv-2604.10632v1/`
- **Companion code:** `/home/matteo/projects/csc/music-flavor-analysis` (Quarto book, Python + R)
- **Data:** Zenodo DOI 10.5281/zenodo.19259231

## What it does in one paragraph

Two complementary experiments that *together* defend a claim of practical importance to this whole research line: **synthetic AST-generated taste labels on the FMA corpus actually preserve the cross-modal structure that human-annotated experimental soundtracks carry**. Experiment 1 is a quantitative transfer audit between the small human-annotated corpus (257 tracks) and the ~49 300-segment FMA-extended corpus. Experiment 2 builds machine-readable food taste vectors from FoodDB chemistry, matches each food to the closest FMA track, and validates that 49 listeners rate those tracks consistently with the food's taste profile. Both converge → the synthetic FMA annotations are perceptually grounded, not artifacts.

This is the dataset-validity backbone for everything else: the same FMA-extended corpus + the experimental soundtracks corpus + the unified HF dataset (`csc-unipd/norm-sonic-seasoning`) the regressor consumes.

## Methodology

### Three data sources, harmonized to a 5-D taste space
1. Experimental soundtracks (257 tracks, human flavor annotations aggregated from 22 published studies).
2. FMA-extended (~49 300 30-s segments) with **synthetic** AST-generated labels (the AST was trained on the 257-track corpus; no FMA audio touched the AST training).
3. FoodDB compounds + nutrients → food-level taste vectors (24 food groups, 992 foods, ~70 000 FART-labeled compounds).

92 shared `librosa` audio features × 11 families: ZCR, chroma (CQT/STFT/CENS), tonnetz, 20 MFCCs, RMS, spectral centroid/bandwidth/contrast(7)/rolloff. Mean+std over 2048-frame / 512-hop windows. The small corpus uses 12-bin chroma (148 features total), the FMA uses 6-bin (92 features). Cross-corpus comparisons restrict to the shared 92.

### Experiment 1 — transfer analysis
Three diagnostics:
1. **Correlation transfer.** Spearman corr profiles audio×flavor in each corpus, then Spearman across the two profile vectors. Per-flavor: sweet ρ=0.719, salty ρ=0.501, spicy ρ=0.475, bitter ρ=0.442, sour ρ=0.377 (all p<0.001). Sweet transfers cleanest, sour worst (still significant). Sign agreement on top-5: **22/25**.
2. **Feature-importance transfer.** Bootstrap RF importance (30 iter, 30 trees, depth 8, FMA subsampled to 5 000). Per-flavor Spearman on the importance vectors: bitter 0.516 highest, sweet 0.328 lowest. Importance is more sensitive than correlation because nonlinear & interaction effects amplify.
3. **Latent-structure compatibility.** Parallel analysis + CCA. First canonical r 0.962 (small) vs 0.910 (FMA). The authors are explicit: **CCA is fitted on full data, so these are descriptive, not predictive.** They want a future cross-validated CCA baseline.

Plus a text-side probe: Kruskal-Wallis (16 top genres, all flavors significant; H stats 6 500–11 500); Dunn post-hoc with Bonferroni; mood-tag effect sizes (42 moods with ≥100 occurrences); TF-IDF + K-means on free-text descriptions (silhouette 0.128, weak but coherent clusters). They note that with N≈49k, statistical significance is trivial, so per-pair effect sizes carry the actual interpretation.

Across both corpora, the dominant feature families are MFCC + spectral contrast + spectral rolloff. **Caveat the authors flag themselves:** because the FMA labels were AST-generated, the spectral dominance could partly reflect AST inductive bias; an ablation restricting features to non-spectral would help disentangle.

### Experiment 2 — perceptual validation
**Pipeline:**
1. **FoodDB → taste vector** via the FART neural classifier (Zimmermann 2024) on per-compound concentrations.
2. **Aggregation** with a Weber–Fechner-inspired logarithmic weighting:
   $$W_f(t) = \alpha \sum_i \ln(1 + c_i)\, P(t \mid i) + \beta \sum_j \ln(1 + n_j)\, \mathbb{1}[\tau_j = t]$$
   where $c_i$ is compound concentration (mg/100 g), $P(t \mid i)$ is FART's predicted taste probability, $n_j$ is nutrient amount, $\tau_j$ is its taste mapping (37 nutrient-taste pairs hand-curated via LLM).
3. **Hyperparameter sweep** over $\alpha/\beta \in [0,3]$ (16 steps) maximizing a composite of Calinski–Harabasz on food-group clusters and per-taste spread. Optimum: $\alpha/\beta = 0.4$. Nutrient-only ($\alpha=0$) is much worse → compound-derived signal carries real structure beyond nutrients.
4. **Umami merged into salty** because the two are highly correlated in FoodDB ($r > 0.8$) and the Western basic-taste design has only five.
5. **20 food targets** spanning single-taste-dominant (milk chocolate, radicchio) and multi-taste (Ramen, Diavola pizza). Match each to nearest FMA chunk by Euclidean distance. Mean compatibility $(1 - d/d_\text{max}) \times 100 = 92.2 \%$, range 86–99 %.

**Listener study:** 49 participants (17 M / 32 F, mean 40.9, SD 19.2, 18–95), each rates 10 random tracks of the 20 on a 7-point Likert per taste, online via PsyToolkit. Most participants used speakers (35), 13 headphones, 1 other. Self-reported hearing/taste impairments flagged but not excluded.

**Statistics:**
- Permutation test (10 K iters) on mean Euclidean distance target↔perceived: $d_\text{obs}=1.527$ vs $d_\text{perm}=2.364$, $z=6.018$, $p<0.0001$.
- Mantel test on distance matrices: $r=0.4519$, $p=0.0001$.
- Procrustes/PROTEST on the configurations: $m^2=0.5113$, $p=0.0001$.
- Power analysis (pre-registered, simulation-based) for the LMM `perceived ~ target + (1|subject) + (1|track)`: power 0.80 at N=30, ≈0.95 at N=49.

Single-taste stimuli (Tiramisù, pudding, milk chocolate) align tightest. Multi-taste stimuli (wasabi sauce, fried seafood) confuse intra-cluster: salty foods tend to swap with each other, bitter with bitter — participants get the macro-cluster right but not the within-cluster discrimination.

## Take-home messages

1. **Cross-modal structure transfers from human to AST-synthetic labels.** This is *the* legitimization for using the FMA corpus as scale data for the regressor.
2. **MFCC + spectral contrast + spectral rolloff dominate** in both corpora — but *be careful*: the FMA's AST inductive bias overlaps with spectral features, so the apparent agreement is partly tautological.
3. **Sweet has the strongest cross-modal evidence** (highest correlation transfer, tightest perceptual alignment in Experiment 2). Sour is the weakest in transfer. Salty/spicy/bitter are intermediate.
4. **The Weber–Fechner logarithmic aggregation matters** ($\alpha/\beta = 0.4$ optimum, nutrient-only is much worse). The pipeline assumption matches psychophysics.
5. **Within-cluster confusion is the residual challenge.** The diagonal in their target-perceived distance matrix shows participants reliably pick the right macro-cluster but not the right specific food — alternative metrics (cosine, Mahalanobis, rank-based) might fix this.
6. **The release is the contribution as much as the result.** All artifacts (compound predictions, food vectors, FMA chunks, target vectors, ratings) on Zenodo + companion code.

## Reference literature

- **Crossmodal & sonic seasoning.** Spence 2011; Crisinel 2009/2010a/b; Knöferle 2015; Motoki 2023; Dematté 2014; Mathiesen 2022; Galmarini 2021; Spanio 2025 (= Article 1).
- **Cross-modal AI.** Ramesh 2021 (DALL·E); Agostinelli 2023 (MusicLM); Poria 2017; Zhao 2020; Spanio 2024.
- **Datasets & weak supervision.** Defferrard 2017 (FMA); Rodriguez 2024 (sonic-seasoning thesis = source of AST-generated FMA labels); Johnson 2017 (CLEVR), Hudson 2019 (GQA), Wu 2024 (SMMQG) for synthetic-supervision precedents.
- **Methods.** Gong 2021 (AST); Zimmermann 2024 (FART); McFee 2015 (librosa); Stoet 2017 (PsyToolkit); Mantel test; Procrustes/PROTEST.
- **FoodDB.**

## Self-flagged limitations to note

- AST inductive bias may inflate apparent feature-importance overlap.
- CCA fitted on full data → treat 0.962 / 0.910 as descriptive only.
- Stimulus selection optimized to *minimize* distance to targets (synthetic labels) → possibly biased toward the hypothesis. Adversarial / random selection would be a stronger baseline.
- $H$-statistics in genre tests inflated by N≈49k; per-pair effect sizes carry the meaning.
- Need: cross-validated CCA / PLS, bootstrap CIs on sign agreement, sub-sampling stability checks, alternative similarity metrics (cosine, Mahalanobis).
