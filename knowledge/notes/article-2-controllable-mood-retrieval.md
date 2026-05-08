# Article 2 — Controllable Embedding Transformation for Mood-Guided Music Retrieval

- **Authors:** Wilkins, Kim, Davies, Bello, McCallum (SiriusXM-Pandora + NYU)
- **Source:** arXiv:2510.20759v2; ICASSP 2026 submission
- **Local path:** `knowledge/arXiv-2510.20759v2/`

## What it does in one paragraph

Introduces a *learned, training-time-light* transformation $f(\mathbf{x}_s, \mathbf{y}_s, \mathbf{y}_t) \mapsto \hat{\mathbf{x}}_t$ that takes a MULE embedding of a seed track and a (seed mood, target mood) pair, and outputs a transformed embedding whose nearest neighbor in the corpus is "the same song but in the target mood" — preserving genre and instrumentation. Trained on a 1.3 M proprietary catalogue + MTG-Jamendo. Beats training-free baselines (random, mood centroid) and approaches an Oracle that needs the full label index at inference.

Not directly about taste, but it is the cleanest recent template for *attribute-controlled retrieval over a frozen audio embedding*, which is exactly the pattern we'd want for "music that's similar but tastier in dimension X" — see the synthesis note for how this maps onto taste.

## Methodology

### Backbone embedding
- **MULE** (McCallum 2022): SoTA self-supervised music representation, 1728-D embedding from a 96-band mel-spectrogram timeline averaged into one vector per song.
- The embedding is *frozen*; only $f(\cdot)$ is trained. Same recipe as our regressor's frozen-encoder + cached embeddings strategy.

### Sampling mechanism (the clever bit)
- You can't directly transform a song's mood like you can transform tempo. So they precompute, for every seed track, the **top-100 most similar tracks per target mood** by cosine similarity in MULE space, store this map, and at training time draw a target uniformly from the top-100.
- When seed mood == target mood, target = seed → forces $f$ to learn an identity.
- Top-100 (vs top-1) avoids embedding hubs and gives diversity.

### Architecture
- $p_s(\cdot)$ projects $\mathbf{x}_s$ from 1728 → 512 (2-layer MLP, ReLU, dropout 0.3).
- $p_y(\cdot)$ projects $(\mathbf{y}_t - \mathbf{y}_s) \in \{-1,0,1\}^4$ from 4 → 128 via a 64-dim hidden layer (dropout 0.4).
- $p_f(\cdot)$ takes the concatenation (640-D) → 1728.

### Loss (the *real* clever bit)
Three complementary terms, each $\lambda=1$:
1. **Cosine** $\mathcal{L}_\text{cosine} = \tfrac{1}{B}\sum (1 - \cos(\hat{\mathbf{x}}_t, \mathbf{x}_t))$ — alignment to target.
2. **Triplet** $\mathcal{L}_\text{triplet} = \max(0, \alpha + \cos(\hat{\mathbf{x}}_t, \mathbf{x}_s) - \cos(\hat{\mathbf{x}}_t, \mathbf{x}_t))$, $\alpha=0.3$ — pushes away from seed.
3. **Cosine BCE** $\mathcal{L}_\text{cosBCE} = \text{BCE}(\sigma(\gamma \cos(\hat{\mathbf{x}}_t, \mathbf{x}_t)), t)$ with $t=1$ when moods match, $t=0.5$ otherwise. Acts as a label-dependent regularizer that *strongly enforces identity when source = target* and *relaxes alignment when they differ*.

Loss ablation (per their Fig. 2):
- cosine alone → high genre P@1, modest mood P@1.
- triplet alone → high mood P@1, genre near random (the only term that explicitly incentivizes movement).
- cosBCE alone → highest genre P@1 ever, near-zero mood transformation.
- All three combined → best balance, both metrics far above random.

### Datasets & training
- 1.3 M proprietary tracks, 4 mood classes (∼ Russell quadrants), 20 genres. Disjoint at artist level, 80/10/10.
- MTG-Jamendo subset: 4 moods (energetic/calm/happy/sad), 94 genres, 40 instruments, 4 k full songs.
- 100 epochs, batch 1024, AdamW, lr 1e-5 (large) / 5e-4 (Jamendo), 3-fold CV on Jamendo.

### Metrics — all P@1 on the *nearest neighbor of the transformed embedding*
- **Mood P@1** vs target mood (transformation success).
- **Genre P@1** vs seed genre (preservation).
- **Inst. J@1** Jaccard on multi-label instrumentation vs seed (preservation, multi-label).

### Headline numbers
- Large dataset: Mood P@1 0.96, Genre P@1 0.32 (3× the centroid baseline). Approaches Oracle Rand-100.
- Jamendo: Mood P@1 ≈ centroid baseline but Genre +25 pp, Inst +27 pp. Surprisingly *beats* the Oracle on Genre P@1 — they hypothesise the noisier user-tag labels and sparser embeddings hurt the Oracle's intra-mood neighbors more than the learned transformation.
- Zero-shot transfer (large-trained → Jamendo): Mood P@1 0.67, only mild gain from fine-tuning → MULE's representation generalizes.

## Take-home messages

1. **Frozen embedding + small learned transformation + smart proxy sampling** is a very economical template for attribute-controlled retrieval. No need to retrain the encoder.
2. **The three-loss combo is *necessary*.** Each loss alone produces a degenerate solution (over-preserve OR over-transform). The interplay is what gives the balance.
3. **Top-K nearest-neighbor sampling rescues the "no signal-level augmentation" problem.** When you can't directly perturb the input to manufacture seed–target pairs (mood, taste), the embedding space gives you the pairs for free.
4. **Oracle Rand-100 is the meaningful upper bound,** not Oracle Top-1 — top-1 is too optimistic.
5. **Cycle-consistency is a free side-benefit** (their commented-out Fig. 4): apply $f$ iteratively, mood transformation persists, genre slowly degrades but stays well above baseline. Useful for sequential "make it happier, then calmer" recommendations.

## Reference literature

- **Music representations.** McCallum 2022 (MULE); Schedl 2018/2021 surveys; Schroff 2015 (FaceNet triplet); Chen 2020 (SimCLR).
- **Closely related controllable retrieval.** McCallum 2024 (tempo-controlled latent transformation — direct precursor); Chu 2025 (Text2FX, audio-text); Guinot 2025 (diffusion text-music retrieval).
- **Disentanglement.** Lee 2020 (disentangled metric learning); Guinot 2024 (leave-one-equivariant); Wilkins 2025 balancing; Tanaka 2025.
- **Datasets/labels.** Bogdanov 2019 (MTG-Jamendo); Russell 1980 (valence-arousal).

## Why this article matters for *us*

We share the architecture: frozen audio encoder, cached embeddings, lightweight head trained on top. Wilkins demonstrates that this same setup can do *controlled retrieval* on top of regression — open the door to "given a track and a target taste vector, retrieve the closest track in our catalogue that matches it" (sonic seasoning recommendation), or "transform an embedding so its nearest neighbor is sweeter".
