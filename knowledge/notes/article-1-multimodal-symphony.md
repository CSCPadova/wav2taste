# Article 1 — A Multimodal Symphony: Integrating Taste and Sound through Generative AI

- **Authors:** Spanio, Zampini, Rodà, Pierucci
- **Source:** arXiv:2503.02823v1; published Frontiers in Computer Science (2025), DOI 10.3389/fcomp.2025.1575741
- **Local path:** `knowledge/arXiv-2503.02823v1/`
- **OSF release:** https://osf.io/xs5jy/
- **Companion repo (cross-cultural follow-up):** `/home/matteo/projects/csc/multimodal-survey-analysis`

## What it does in one paragraph

Fine-tunes the small (300 M) MusicGEN on a captioned, taste-tagged version of Guedes & Quaresma's *Taste & Affect Music Database* and asks two questions: (a) does the fine-tuned model produce music that listeners judge as more taste-coherent than the base model, and (b) what mediates the synesthetic effect? The answer to (a) is yes for sweet, sour, bitter (n=111 online survey), no for salty. The answer to (b) is *emotion mediates a lot, temperature mediates separately, and roughly half of the variance is left unexplained*.

## Methodology

### Dataset preparation
- Start from Taste & Affect Music Database (Guedes 2023): 100 instrumental tracks, normed for sweet/bitter/salty/sour + emotion + valence/arousal.
- Authors hand-write captions per track: tempo, key, instrumentation, plus a taste keyword if the original score is **>25 %** for that taste.
- A track can have multiple taste tags (this is why salty tracks often carry sweet, biasing the fine-tune).

### Model
- MusicGEN small, 300 M params, transformer LM over EnCodec residual-VQ tokens at 32 kHz.
- 30 epochs, batch 16, lr 1e-4 cosine, AdamW (wd 0.01), 2 000 updates/epoch, 2× RTX 3090 (DEI Blade cluster).
- Why MusicGEN over MusicLM (closed) or Riffusion (no long-term coherence + spectrogram bottleneck): open-source + transformer-based + EnCodec.

### Generated stimulus dataset
- Prompt template: `<TASTE> music, ambient for fine restaurant`. Genre is forced to "ambient" because qualitative tests showed classical was disattended (small share of MusicGEN's 20 k h training data) and ambient gave the most neutral reception.
- 100 clips per model (base & fine-tuned), 25 per taste, 15 s each.

### Objective metric
- Fréchet Audio Distance (FAD) via fadtk, on both VGGish (per the MusicGEN paper) and EnCodec (matches the model's internal representation).
- Result: VGGish 3.184 → 2.579, EnCodec 121.5 → 107.6. Fine-tuned model is closer to the reference distribution despite the fine-tuning corpus being only ~1 h.

### Subjective evaluation (PsyToolkit, n=111)
- Demographics: 61 M / 46 F / 2 other / 2 NA; mean age 32 (19–75); hearing experience 38 pro / 43 amateur / 30 inexperienced.
- **Task A:** pairwise (base vs fine-tuned) on a 0–10 slider; 5 trials/participant; taste category shown as text. Score normalization $S(x,m)$ flips the slider so 10 always means fine-tuned.
- **Task B:** single clip + rate 12 adjectives (4 tastes + 6 Ekman emotions + hot/cold), 1–5 each, 3 trials/participant.

### Statistics
- Task A overall: Wilcoxon signed-rank vs median 5 → fine-tuned preferred ($W=73\,966$, $p<0.001$).
- Per-taste with Bonferroni: sweet $p<0.001$, sour $p=0.030$, bitter $p=0.013$ all favor fine-tuned; **salty $p=1.000$, base actually preferred (one-sided Wilcoxon $p\approx 0.003$).**
- Task B ANOVA: $\text{value} \sim \text{prompt} \times \text{adjective} + \text{hearing\_experience} + \text{eating\_experience} + \text{gender}$. Significant: prompt, adjective, hearing experience, prompt:adjective. NOT significant: gender, eating experience.
- Tukey HSD: sour prompts get higher scores overall; anger/disgust low; hot, cold, sad high.
- Factor analysis (4 factors, oblique, ML, `psych`): F1 negative-valence cluster (bitter+sour+anger+disgust+fear); F2 sweet+happy+hot+sad; F3 hot/cold = temperature axis; F4 salty+happy+surprise. Cumulative variance 46 %.

## Take-home messages

1. **Fine-tuning works for taste prompts.** MusicGEN can learn taste-aware generation from ~1 h of carefully captioned, taste-tagged music.
2. **Salty is the systematic failure.** The training corpus skews sweet, ambient music lacks the short, punchy, steady-rhythm features Wang et al. (2021) tied to salty perception. **This is the single most-cited weakness across the entire research line — keep it in mind when discussing salty results in the regressor.**
3. **Emotion is a partial mediator.** Positive-valence tastes (sweet) cluster with positive emotions; negative-valence tastes (bitter, sour) cluster with negative emotions. Temperature is a separate axis (factor 3).
4. **Hearing experience matters; gender and eating experience do not.** Amateur listeners gave systematically higher ratings than professionals or naïves (response-style effect — a weakness the cross-cultural follow-up also confirms).
5. **About half the variance is unexplained** — 4 factors capture 46 % of variance. There is room for additional latent structure (timbre, tempo, dynamics) not captured by the 12 adjectives.

## Reference literature it builds on

- **Crossmodal psychology.** Spence 2011 (taxonomy: structural, statistical, semantic correspondences); Köhler 1929 (baluba/takete); Holt-Hansen 1968/1976 (beer–pitch); Crisinel 2009/2010a/b (implicit pitch-taste, timbre-taste); Knöferle 2012/2015; Wang 2016 (gradient sour > sweet > bitter pitch); Mesz 2011/2012/2023; Galmarini 2021; Hauck 2022; Spence 2020 temperature.
- **Generative music.** Copet 2024 (MusicGEN); Agostinelli 2023 (MusicLM); Forsgren 2022 (Riffusion); Vaswani 2017; Défossez 2022 (EnCodec); Zeghidour 2021 (RVQ); Kilgour 2019 (FAD); Gui 2024 (fadtk); Diwakar 2024.
- **Datasets.** Guedes & Quaresma 2023 (Taste & Affect Music Database).
- **Methods.** Stoet 2017 (PsyToolkit); Ekman 1992; Russell circumplex.

## Notable limitations the authors call out

- n=111, mostly same region/age → external validity. Cross-cultural follow-up is exactly addressing this.
- 12 adjectives don't fully cover Russell's circumplex.
- No priming / preparatory stimuli (Taylor 2014; Rentfrow 2011) → response variability.
- "Salty" is structurally hard for an ambient-genre training set.
