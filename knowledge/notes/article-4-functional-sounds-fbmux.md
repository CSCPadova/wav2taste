# Article 4 — Predicting Perceived Semantic Expression of Functional Sounds Using Unsupervised Feature Extraction and Ensemble Learning

- **Authors:** Frommholz, Lepa, Virkus, Weinzierl, Helberger (TU Berlin + UX Sound Innovation Lab)
- **Source:** TISMIR 9(1), 50–65, 2026 — DOI 10.5334/tismir.290 (CC-BY 4.0)
- **Local path:** `knowledge/tismir.xml`
- **Code:** Zenodo DOI 10.5281/zenodo.18404881 (Substudy 2; Substudy 1 partly under third-party licensing)

## What it does in one paragraph

A three-stage MIR pipeline for **functional UX sounds** (notification chimes, startup sounds, alerts — 805 of them) that predicts perceived expression along the 19-dimensional FBMUX framework (Status, Appeal, Brand Identity). It uses GMM + LDA for *unsupervised feature extraction* (timbre, chroma, loudness topics), Random Forest multi-output regression for prediction, and a 46-participant listening study for validation. Despite a modest $R^2 = 0.16$, the predictions correlate with human classifications well above chance, and the per-dimension predictability tracks the per-dimension factor reliability — the inter-rater ceiling effect is the upper bound, not a methodological failure. **Methodologically the most relevant article in this folder for the regressor**, because it tackles exactly the same problem shape: small dataset, high subjectivity, high-dimensional perceptual targets, no objective ground truth.

## Methodology

### Substudy 1 — feature extraction (the GMM/LDA topic pipeline, after Mauch 2015)

**Three acoustic streams, two-stage clustering for each:**

| Stream  | Frame-level descriptor | Frame clustering | Sample-level histogram | Topic model |
|---------|-----------------------|------------------|------------------------|-------------|
| Timbre  | 24 MFCCs + ZCR (25-D); PCA with Kaiser ≥1 | GMM, $k$ via BIC → 48 clusters | counts of frame clusters | LDA, $k$ via coherence grid → **16 timbre topics** |
| Chroma  | 12-D chromagram, rolling 33-frame median, threshold 0.8, transposed so dominant pitch class is 0 | (no GMM — relative pitch indices act as words directly) | sample-wise relative-pitch histograms | LDA → **14 chroma topics** |
| Loudness | Zwicker (ISO 532-1) via Mosqito @ 48 kHz, downsampled | GMM, $k$ via BIC → 38 clusters | counts | LDA → **8 loudness topics** |

Total **38-D topic vector** per sound. Topics are labeled by inspecting prototypical histograms + listening to top-probability sounds per topic, with two sound designers consulted.

Why this matters: 805 short sounds, Western-skewed, design-curated. The topic distribution itself is interesting — chroma is concentrated on minor thirds + repeated base notes, timbre is more spread, loudness even more spread. Confirms that UX sound design avoids dissonant or extreme acoustics by convention.

### Substudy 2 — prediction
**Targets.** 19 FBMUX dimensions in 3 communication levels — Status (7), Appeal (5), Brand Identity (7) — each measured by 3 questionnaire items, integrated by confirmatory factor analysis. Median factor scores across raters per sound, on a Z-standardized scale. Each dimension has a McDonald's $\omega$ reliability (in Supplement A).

**Configurations explored (12 total):**
- Learning paradigm × {RF, DNN}.
- Output config × {multi-output all 19, multi-output level-wise (3 sub-models), single-output (19 sub-models)}.
- Industry metadata × {7-D one-hot concatenated to topic vector, off}.

K-fold CV with $k \in \{3,4,5,6\}$, stratified on target distribution. Grid search over hyperparameters. Linear regression baseline. Best: **multi-output RF + industry metadata, $R^2 = 0.16$.**

**Interpretability:**
- **Permutation importance** (RMSE-based): timbre topics *Low Pulses, Bells, High Rings* dominate; chroma's *Minor Thirds II, Tritones, Major Seconds (C-D)* (dissonant intervals — tension cues); loudness flat across topics → loudness is dimension-specific not global.
- **SHAP (TreeSHAP for RF, base SHAP for DNN):** Status → loudness dominant; Appeal → loudness + timbre; Brand Identity → timbre dominant. Chroma never contributes much.
- **Factor reliability vs predictability**: $r=0.64$, $p=0.003$ — internally consistent dimensions are easier to predict. *Being ready* and *Having news* highest; *Process ongoing* and *Dominance* lowest. **This is exactly the kind of plot we should produce for the taste regressor** — per-target inter-rater agreement vs per-target Pearson r.
- **Mahalanobis distance ambiguity check**: each communication level forms a correlated feature space, "ideal unambiguous" expressions are unit vectors; correlate predicted-vs-ground-truth Mahalanobis-distance matrices. Result: $r_\text{status}=0.738$, $r_\text{appeal}=0.858$, $r_\text{brand}=0.959$. Captures whether the model preserves *perceived clarity*, not just point predictions.

### Substudy 3 — perceptual validation
46 participants (mean 33, mostly male, mostly German); 17 stimuli selected for highest-margin single-dimension expression; LimeSurvey, 10–15 min, 7 status / 5 appeal / 7 brand-identity options shown as relatable phrases. Classification accuracy: **status 38.3 %, brand 32.2 %, appeal 27.7 %**, all binomial $p \le 0.003$. **Fleiss $\kappa$: 0.099–0.186 — only "slight" inter-rater agreement.** The model–human alignment is at the same order of magnitude as human–human agreement. They explicitly use this to argue that the perceptual ceiling is the real bound.

## Take-home messages

1. **The inter-rater ceiling is the metric you should report against.** Frommholz formalizes this for a 19-D, $\omega \in [0.5, 0.9]$ space. We have hard-coded human agreements per source/taste in `inter_rater.py` — we should *publish them next to the model's per-target Pearson r*, like the paper's Figure 3.
2. **GMM + LDA + RF beats DNN on small N + high subjectivity.** The DNN plateaued during training despite extensive search; RF mitigates overfitting and exposes interpretable topic axes. Confirms the regressor's MFCC baseline as a sanity floor — and suggests adding a GMM/LDA-topic baseline as an *interpretable* counterpart.
3. **Multi-output (joint) > single-output.** Joint training across correlated dimensions outperformed per-dimension models — the same argument we use for "one model, 5 outputs, masked MSE" in the regressor.
4. **Metadata matters.** Industry one-hot lifted $R^2$ from 0.126 to 0.160 → in our setup, source one-hot (FMA / soundtracks / valentina / brayan / tasty-musicgen) might do the same.
5. **SHAP/permutation by feature family is a legible story.** "Status uses loudness; Brand uses timbre" is a single sentence the reader remembers. We could make the analogous statement for tastes ("salty uses spectral contrast; sweet uses MFCCs", etc.) once we add explainability.
6. **Mahalanobis distance is a clean ambiguity proxy.** Predicted-vs-true distance to a "clear single-taste" unit vector. We currently bootstrap CIs around per-target metrics; this is a richer probe.
7. **Even modest R² is publishable** when the inter-rater ceiling is low and the validation experiment confirms the model captures human-relevant structure.

## Reference literature

- **Topic modeling for audio.** Mauch 2015 (the direct progenitor — pop music evolution); Hu & Saul 2009 (LDA on chromagrams); Kim 2012 (LDA on MFCC clusters as "acoustic words"); Aucouturier & Pachet 2004 (GMM/MFCC).
- **Evaluation under subjectivity.** Flexer 2014; Flexer 2021; Schedl 2013; Friberg 2014. *McDonald's $\omega$ for factor reliability.*
- **Music emotion recognition (regression baselines).** Russell 1980; Yang 2008; Wang 2012; Lepa 2020a/b (ABC_DJ — direct methodological progenitor for FBMUX); Kang & Herremans 2024 survey.
- **FBMUX framework.** Virkus 2025a/b/c; Schulz von Thun 1981.
- **Interpretability.** Lundberg & Lee 2017 (SHAP); Lundberg 2020 (TreeSHAP); Mahalanobis 1936.
- **Loudness.** ISO 532-1; Aures 1985; Bismarck 1974; Mosqito (Green Forge Coop 2024).

## Why this article matters for *us*

It's the **methodological mirror** of the regressor. Same constraints: small N, high subjectivity, multi-dimensional perceptual targets, missing or ambiguous labels, joint multi-output formulation, encoder-agnostic features. Their 19 FBMUX dimensions are our 5 tastes. **Every methodological choice they make has a candidate analog in our codebase** — see `research-timeline.md` for the concrete adaptations.
