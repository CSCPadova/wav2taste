# Research timeline + synthesis + ideas for the regressor

## 1. Timeline of the research line

The following table arranges the relevant publications and codebases on a single arrow, so we can see where `sonic-taste-regressor` fits. Dates are publication / submission years; "ours" marks Padova/CSC work.

| When | Work | Modality direction | Contribution | Sample / N |
|------|------|--------------------|--------------|------------|
| 1929 | Köhler — *Gestalt Psychology* | shape ↔ phoneme | First documented crossmodal correspondence (baluba/takete) | foundational |
| 1968–76 | Holt-Hansen — *Perceptual & Motor Skills* | beer ↔ pitch | Earliest empirical pitch-taste correspondence | mixed replication |
| 2009–10 | Crisinel & Spence (*Chemosensory Perception*, *AS*, *Food Quality and Preference*) | tone ↔ taste | Implicit-association tasks: high pitch ↔ sweet/sour, low pitch ↔ bitter; piano (sweet) vs trombone (bitter) timbre | 20–60 |
| 2011 | Spence — *i-Perception* | – | Crossmodal taxonomy: structural / statistical / semantic | review |
| 2012–16 | Knöferle, Mesz, Wang | music ↔ taste | Pitch-taste gradient with real tastants; *dolce*-style semantic priming | 20–80 |
| 2023 | Guedes & Quaresma — *Food Quality and Preference* | music → taste | **Taste & Affect Music Database** — 100 normed instrumental tracks for sweet/bitter/salty/sour + emotion | n=329 raters |
| 2024 | Zimmermann et al. — *FART* | compound → taste | Neural classifier mapping SMILES to taste probabilities | – |
| 2024 | Rodriguez — sonic-seasoning thesis | music → taste | AST fine-tuned on Guedes 2023 → labels FMA at scale (~49 K segments) | – |
| **2025** | **Spanio, Zampini, Rodà, Pierucci — Frontiers in Computer Science** *(Article 1)* | **taste → music** | Fine-tuned MusicGEN; PsyToolkit n=111; salty fails, sweet/sour/bitter succeed | 111 |
| 2025 | McCallum (SiriusXM) — *Similar but Faster* | tempo-controlled latent | Direct precursor to Wilkins 2026 — first attribute-controlled embedding transformation | – |
| **(in flight)** | **Multimodal-survey-analysis (Spanio et al.)** | cross-cultural extension of Article 1 | JP / ES / IT / Other; raw country effect = response-style; surviving cross-cultural signal lives in prompt × adjective structure; salty fails *everywhere* | n ~ 250 across 4 cohorts |
| **2026** | **Spanio, Frezzato, Rodà — SMC** *(Article 3)* | **dataset normalization + perceptual validation** | Cross-modal structure transfers from human (257) to AST-synthetic FMA labels (49 K); FoodDB→FART→target-vector pipeline validated by 49 listeners (Mantel r=0.45, Procrustes m²=0.51) | 49 listeners + 22 source studies |
| **2026** | **Wilkins et al. — ICASSP** *(Article 2)* | mood-controlled retrieval | Triplet+cosine+cosBCE on MULE; controlled retrieval over a frozen embedding | 1.3 M + MTG-Jamendo |
| **2026** | **Frommholz et al. — TISMIR** *(Article 4)* | UX sound → 19 perceptual dims | GMM/LDA topics + RF + SHAP/Mahalanobis; perceptual ceiling explicitly framed | 805 sounds, 46 listeners |
| **now** | **`sonic-taste-regressor` (this repo)** | **music → taste (regression)** | Encoder ablation suite over `csc-unipd/norm-sonic-seasoning`; closes the loop with Article 1 (taste → music) and Article 3 (data validity) | 270 train / source-stratified test |

### Reading the timeline

Three orthogonal directions converge at the current project:

```
                  taste → music                    (Article 1, MusicGEN fine-tune)
                       ↑
   crossmodal psych ───┼─── synthetic-label transfer (Article 3, FMA-AST pipeline)
                       ↓
                  music → taste                    (this repo, encoder ablation)
                       ⤥
                  controlled retrieval             (Article 2 template)
                  perceptual ceiling reporting     (Article 4 template)
                  cross-cultural validity          (multimodal-survey-analysis)
```

The **regressor closes the perception loop**: Article 1 generates audio from a taste prompt, the regressor tries to recover the taste from audio. If both work well, we have a measurable inverse pair that sonic-seasoning research has lacked.

## 2. Cross-cutting findings (true across the whole line)

1. **Sweet has the strongest crossmodal evidence** — top correlation transfer in Article 3 (ρ=0.72), largest Task-A effect in Article 1 (p<0.001), tightest perceptual alignment in Article 3 Experiment 2.
2. **Salty is the universal failure mode** — Article 1 (base preferred for salty), multimodal-survey-analysis (every cohort shifts away from fine-tuned salty), Article 3 (fewest training rows, weakest correspondence). The reason is structural: ambient music lacks the short, punchy, steady-rhythm features Wang et al. (2021) tied to salty. *Frame this as established, not surprising.*
3. **Sour and bitter group with negative valence and lower temperature**, sweet groups with positive valence and warmth. Confirmed by factor analysis in Article 1, by Article 3's distance matrix, and consistent with Spence 2020 (temperature crossmodal review).
4. **The inter-rater ceiling caps achievable performance.** Article 4 makes this formal (Fleiss κ ≈ 0.10–0.19; per-dim R² correlates r=0.64 with factor reliability). Article 1's hearing-experience effect is the same phenomenon. *Our regressor's per-target Pearson r should be reported alongside the inter-rater Pearson r already in `inter_rater.py`.*
5. **Frozen encoder + small head + cached embeddings is the dominant architecture.** Article 2 uses MULE + MLP. We use AST/CLAP/MERT/etc + MLP. Article 4 uses GMM/LDA topics + RF. Whatever encoder, the head stays small.
6. **Multi-output joint training beats per-target.** Article 4 explicitly tested this; we already do it (one model, 5 outputs, masked MSE).
7. **Synthetic / weak labels carry real structure** — but they share inductive bias with the labeling model (AST in our case). Article 3 explicitly flags this and asks for a non-spectral feature ablation.

## 3. Methodological transplants we should consider for the regressor

These are concrete, file-level adaptations from the four articles into our own codebase. Some are short, some are projects.

### Cheap and high-value (½–1 day each)

1. **Per-target predictability vs inter-rater agreement plot (Frommholz Fig. 3).**
   For each taste, plot McDonald's ω (or just our Pearson agreement from `pearson/`) on the x-axis and the regressor's per-target Pearson r on the y-axis. A point above the diagonal would mean the model exceeds human consistency (likely overfit); a point well below means there's room to grow. *File:* extend `analysis.py` or `compare.py`.

2. **Mahalanobis-distance ambiguity probe (Frommholz §4.1.3).**
   Define unit-vector "ideal pure-taste" stimuli; for each test track, compute the Mahalanobis distance from prediction → unit vector and ground truth → unit vector; report the correlation between the two distance vectors. Captures whether the model preserves *perceived clarity*, not just point predictions. *File:* new metric in `metrics.py` or `analysis.py`.

3. **Mantel + Procrustes on stimulus-stimulus distance matrices.**
   For our test set, compute the 20×20 Euclidean distance matrix among predicted taste vectors and among ground-truth vectors; Mantel + PROTEST tells us whether the *relational geometry* survives, not just per-stimulus error. The R machinery is already in `music-flavor-analysis/notebooks/04-perceptual-experiment.qmd`. *File:* new section in `analysis.py`.

4. **Bootstrap CIs on per-target Pearson r and feature importance** *(already present for some of this — extend per Article 3's missing-CI complaint).* Sub-sample stability check on the FMA-derived part of the dataset.

5. **Source one-hot as input to the head** (Frommholz industry metadata). Indicates which sub-corpus a track came from (FMA / valentina / brayan / tasty-musicgen / soundtracks). Lifted Frommholz's R² from 0.126 to 0.160. Concatenate to the encoder embedding before the MLP. *File:* `model.py`.

### Medium-effort (1–3 days)

6. **GMM + LDA topic-feature baseline** (Frommholz § Sub1) as an *interpretable* counterpart to MFCC baseline. Same input pipeline (MFCC + ZCR + 12-bin chromagram + Zwicker loudness via Mosqito), same two-stage clustering, output a topic vector. Register as a new encoder named `gmm-lda-topics` in `encoders/`. Even if it doesn't beat learned encoders, the topic labels are publishable in their own right.

7. **SHAP attribution per-target.** Once we have the head trained, run TreeSHAP (if RF baseline) or DeepSHAP (for the MLP head) on the embedding dimensions. Aggregate by feature family if we use librosa-style features, or just rank embedding dims. Article 4's "Status uses loudness; Brand uses timbre" sentence is a single sentence the reader remembers — we want the analog: "salty uses spectral contrast / MFCCs 12–18, sweet uses MFCCs 1–6", or whatever pops out.

8. **Cross-validated CCA between encoder embeddings and the 5-D taste targets.** Article 3 explicitly flagged that their full-data CCA (0.96 / 0.91) was descriptive only and asked for held-out validation. We can do this for free per encoder: 5-fold CV, report cross-validated canonical correlations. Adds a representation-quality probe orthogonal to the regression metrics.

9. **Power analysis for any future listener study we run.** Adapt `music-flavor-analysis/notebooks/03-power-analysis.qmd` template to the regressor's evaluation setting (validate model predictions against listener ratings on N tracks). Tells us how many listeners we need before running anything.

### Larger projects (1+ week)

10. **Taste-controlled embedding transformation à la Wilkins (Article 2).**
    Direct adaptation: for any encoder, train $f(\mathbf{x}_s, \mathbf{y}_s, \mathbf{y}_t)$ where $\mathbf{y}$ is now the 5-D taste target rather than a one-hot mood. Loss: cosine + triplet (target = nearest track of the desired taste profile in MULE / our encoder space) + cosBCE (with $t=1$ if seed and target taste match within ε, else 0.5). Sampling: top-100 nearest tracks per taste-profile bucket of the FMA-extended corpus. Use case: **sonic-seasoning recommendation engine** — "give me a track similar to this one but more sweet". This is exactly the controllable retrieval pattern needed for restaurant / dining-experience applications.

11. **Cycle-consistency loop closure with Article 1's MusicGEN fine-tune.**
    Generate music from a taste prompt with the fine-tuned MusicGEN; pass it through the regressor; check whether the recovered taste vector matches the prompt. A diagonal-leaning $5 \times 5$ confusion matrix (or, better, mean cosine similarity of input prompt vs recovered prediction) is a *single number* that summarises the entire research line's claim. If it's diagonal, the loop is closed; if salty drops out, we've quantified the salty failure across both halves.

12. **Use the FMA AST-labeled data as additional weak supervision** for the regressor head. Cache embeddings for a sample of `train_processed.csv` and use them with synthetic labels as a regularizer. Article 3 already certified that the structure transfers — *but* we'd inherit AST inductive bias on spectral features, so we should ablate (full / FMA-only / soundtracks-only) to disentangle.

13. **Cross-cultural evaluation** of the regressor's predictions. The JP / ES / IT / Other ratings from `multimodal-survey-analysis` give us four cohorts on the same 12 adjectives. Compute per-cohort Pearson r between the regressor's predictions and each cohort's mean ratings. Hypothesis: structure (relative ordering) generalizes; level (absolute ratings) doesn't. Same finding shape as Experiment 2 in the cross-cultural paper.

## 4. Discussion-level points to fold into our paper

These are framing points, not experiments — observations the prior literature hands us for free.

1. **Position the regressor as the inverse of Article 1.** Article 1 demonstrated `taste → music` works; we are showing `music → taste` works. The pair is the closed loop. Cite Article 1's salty failure and discuss whether the regressor reproduces it — likely yes, given the same dataset bias + Wang 2021's structural argument that ambient music doesn't carry salty cues.

2. **Use Frommholz's "perceptual ceiling" framing.** Don't apologize for moderate per-target Pearson r — report it next to the inter-rater ceiling (already in `pearson/`). Article 4's $R^2=0.16$ is publishable in TISMIR because the inter-rater ceiling is also low; the same argument works for us.

3. **Take Article 3's caveat about synthetic-label inductive bias seriously.** Our HF dataset includes both human-annotated (valentina, brayan, original) and AST-synthesized rows. Run two flavors of every metric: full dataset + human-only. If a learned encoder beats MFCC mainly on the synthetic-label rows, that's an inductive bias artifact, not a perceptual win.

4. **Structure-not-level cross-cultural framing** from `multimodal-survey-analysis/MEMORY.md` is portable. If we ever evaluate the regressor on responses from multiple cohorts, the right metric is rank-order agreement (Spearman / Mantel) rather than absolute Pearson, because response-style differences inflate level effects.

5. **Sweet > sour > bitter > spicy > salty** is the consistent ordering of crossmodal strength across the entire line. State it once, cite Articles 1 and 3, then read the regressor's per-target results in light of it.

6. **Spence's three mechanisms (structural / statistical / semantic).** When discussing what features the regressor relies on, map to Spence: spectral contrast / MFCCs are *structural*, genre / mood metadata are *statistical*, captioned tags ("sweet ambient music") are *semantic*. Frommholz's SHAP-by-family analysis is the methodological way to make this concrete.

## 5. Concrete next-step proposal (if I had to pick one)

If we want a single, contained next experiment that *directly* uses the prior work and produces a paper-quality result, my recommendation is **#1 + #2 + #5 + #11** as a bundle:

> **"Closing the loop"** — wire the fine-tuned MusicGEN (Article 1) and the regressor together: generate N tracks per taste prompt, pass through the regressor, plot the $5 \times 5$ recovered-prompt vs intended-prompt confusion matrix; report (a) per-target Pearson r vs the regressor's Pearson r on the human-annotated test split, (b) the same matrix overlaid with the inter-rater ceiling from `inter_rater.py`, (c) a Mahalanobis ambiguity score per generated track. The result is a single figure that quantifies *how well taste survives the taste→music→taste round trip*, and it would be the natural evaluation framework for the next iteration of the fine-tuned MusicGEN.

Cost: ~3 days of work, mostly plumbing. Payoff: closes the research-line loop in one sentence.

## 6. Quick reference — names and "what they did" one-liners

- **Spence 2011** — crossmodal taxonomy paper everybody cites.
- **Crisinel & Spence 2010** — implicit pitch-taste, the empirical anchor.
- **Wang 2016 / Wang 2021** — pitch gradient and salty-feature characterization.
- **Guedes & Quaresma 2023** — the taste-rated music corpus that everything trains on.
- **Copet 2024 / Defossez 2022 / Zeghidour 2021** — MusicGEN, EnCodec, RVQ stack.
- **Gong 2021** — AST.
- **McCallum 2022** — MULE.
- **Mauch 2015** — GMM/LDA-topic methodology Frommholz extends.
- **Lundberg 2017 / 2020** — SHAP / TreeSHAP.
- **Mahalanobis 1936** — distance metric for ambiguity.
- **Russell 1980** — circumplex model of affect.
- **Stoet 2017** — PsyToolkit (the survey backbone for both Article 1 and Article 3).
