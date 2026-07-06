"""Taste-controlled embedding transformation, after Wilkins et al. ICASSP 2026.

This module implements the architecture and loss design specified in
Chapter 8 of the paper. It is encoder-agnostic: training and inference
operate on cached embeddings, so any encoder in the suite can be used
as the backbone.

Three components:

- :class:`TransformationHead` -- the 3-MLP $g(\\mathbf{x}_s, \\mathbf{t}_s,
  \\mathbf{t}_t) \\mapsto \\hat{\\mathbf{x}}_t$ stack.
- :func:`triplet_cosine_cosbce_loss` -- the three complementary loss terms
  combined into a single scalar.
- :func:`build_taste_bucket_index` -- precomputes the top-$K$ most
  similar tracks within each discrete taste bucket for every track in a
  corpus, so training-time sampling is an O(1) lookup.

Training itself is invoked via the ``wav2taste study transform``
subcommand (planned; requires a cached embedding corpus large enough to
populate the bucket index, e.g. the FMA-extended embeddings).

References
----------
Wilkins et al., "Controllable Embedding Transformation for Mood-Guided
Music Retrieval", ICASSP 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


# =====================================================================
#   Architecture
# =====================================================================


class TransformationHead(nn.Module):
    """3-MLP head mapping a seed embedding + taste shift to a target embedding.

    The architecture mirrors Wilkins et al. (ICASSP 2026) with the only
    change being that ``y_dim`` is the 5-D continuous taste shift vector
    rather than a one-hot mood difference.

    Parameters
    ----------
    embedding_dim:
        Dimension $D$ of the encoder embedding.
    y_dim:
        Dimension of the taste shift vector (5 for sweet/bitter/salty/sour/spicy).
    seed_hidden:
        Hidden width of the seed projection MLP. Default 1024.
    seed_proj:
        Output width of the seed projection. Default 512.
    label_hidden:
        Hidden width of the label projection MLP. Default 64.
    label_proj:
        Output width of the label projection. Default 128.
    seed_dropout, label_dropout, fuse_dropout:
        Dropout rates inside the three projection layers.
    """

    def __init__(
        self,
        embedding_dim: int,
        y_dim: int = 5,
        *,
        seed_hidden: int = 1024,
        seed_proj: int = 512,
        label_hidden: int = 64,
        label_proj: int = 128,
        seed_dropout: float = 0.3,
        label_dropout: float = 0.4,
        fuse_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.y_dim = y_dim
        self.seed_proj = nn.Sequential(
            nn.Linear(embedding_dim, seed_hidden),
            nn.ReLU(),
            nn.Dropout(seed_dropout),
            nn.Linear(seed_hidden, seed_proj),
        )
        self.label_proj = nn.Sequential(
            nn.Linear(y_dim, label_hidden),
            nn.ReLU(),
            nn.Dropout(label_dropout),
            nn.Linear(label_hidden, label_proj),
        )
        self.fuse = nn.Sequential(
            nn.Dropout(fuse_dropout),
            nn.Linear(seed_proj + label_proj, embedding_dim),
        )

    def forward(self, x_s: Tensor, taste_shift: Tensor) -> Tensor:
        seed = self.seed_proj(x_s)
        label = self.label_proj(taste_shift)
        return self.fuse(torch.cat([seed, label], dim=-1))


# =====================================================================
#   Loss design
# =====================================================================


def triplet_cosine_cosbce_loss(
    pred: Tensor,
    seed: Tensor,
    target: Tensor,
    bucket_match: Tensor,
    *,
    triplet_margin: float = 0.3,
    cosbce_gamma: float = 3.0,
    lambdas: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[Tensor, dict[str, Tensor]]:
    """Three complementary losses combined into a single scalar.

    Parameters
    ----------
    pred, seed, target:
        ``(B, D)`` tensors.
    bucket_match:
        ``(B,)`` bool tensor: True where the seed and target taste bucket
        are within the matching epsilon (forces identity).
    triplet_margin:
        Margin $\\alpha$ in the triplet term.
    cosbce_gamma:
        Scaling factor $\\gamma$ in the cosine-BCE term.
    lambdas:
        Per-loss weights ``(cosine, triplet, cosbce)``.
    """
    cos_pt = nn.functional.cosine_similarity(pred, target, dim=-1)
    cos_ps = nn.functional.cosine_similarity(pred, seed, dim=-1)

    cosine = (1.0 - cos_pt).mean()
    triplet = torch.clamp(triplet_margin + cos_ps - cos_pt, min=0.0).mean()

    bce_target = torch.where(
        bucket_match,
        torch.full_like(cos_pt, 1.0),
        torch.full_like(cos_pt, 0.5),
    )
    cosbce = nn.functional.binary_cross_entropy_with_logits(
        cosbce_gamma * cos_pt, bce_target,
    )

    total = (
        lambdas[0] * cosine
        + lambdas[1] * triplet
        + lambdas[2] * cosbce
    )
    components = {"cosine": cosine.detach(), "triplet": triplet.detach(),
                  "cosbce": cosbce.detach()}
    return total, components


# =====================================================================
#   Bucket index
# =====================================================================


@dataclass
class BucketIndex:
    """Precomputed top-$K$ similar tracks per (seed, target bucket) pair.

    ``top_k_by_bucket[i][b]`` is a list of corpus indices ``j`` (excluding
    ``i``) that are the top-$K$ most similar tracks to ``i`` whose taste
    profile falls into bucket ``b``. Used for fast training-time sampling
    of proxy targets.
    """
    bucket_ids: np.ndarray            # (N,) int: bucket of each corpus track
    n_buckets: int
    top_k: int
    top_k_by_bucket: dict[int, dict[int, np.ndarray]]


def discretise_taste_axis(taste_vectors: np.ndarray, n_bins: int = 3) -> np.ndarray:
    """Per-axis discretisation into ``n_bins`` equal-width bins on [0, 1].

    Returns ``(N,)`` int bucket ids in ``[0, n_bins**5)``.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    binned = np.digitize(taste_vectors, bin_edges)  # (N, 5) ints in [0, n_bins-1]
    bucket_ids = np.zeros(binned.shape[0], dtype=np.int64)
    base = 1
    for d in range(binned.shape[1]):
        bucket_ids += binned[:, d] * base
        base *= n_bins
    return bucket_ids


def discretise_centroid(
    taste_vectors: np.ndarray,
    *,
    n_centroids: int = 8,
    seed: int = 11,
) -> np.ndarray:
    """K-means discretisation of the 5-D taste-profile space.

    The natural alternative to per-axis bucketing when N is small enough
    that ``n_bins ** 5`` is degenerate (e.g. the ~270-row human-annotated
    corpus). Returns ``(N,)`` int bucket ids in ``[0, n_centroids)``.
    """
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_centroids, random_state=seed, n_init=10).fit(taste_vectors)
    return km.labels_.astype(np.int64)


def build_taste_bucket_index(
    embeddings: np.ndarray,
    taste_vectors: np.ndarray,
    *,
    n_bins: int = 3,
    top_k: int = 100,
    bucket_ids: np.ndarray | None = None,
) -> BucketIndex:
    """Precompute, for each track $i$ and bucket $b$, the top-$K$ most similar
    corpus tracks in bucket $b$ by cosine similarity in encoder space.

    The returned :class:`BucketIndex` is the read-only object the training
    loop's data sampler consumes. If ``bucket_ids`` is provided, the
    discretisation step is skipped (useful for centroid bucketing or any
    other custom scheme).
    """
    n = embeddings.shape[0]
    if taste_vectors.shape[0] != n:
        raise ValueError("embeddings and taste vectors must align in N")
    # Normalise once for cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalised = embeddings / np.clip(norms, 1e-12, None)
    if bucket_ids is None:
        bucket_ids = discretise_taste_axis(taste_vectors, n_bins=n_bins)
    if bucket_ids.shape[0] != n:
        raise ValueError("bucket_ids must align with embeddings in N")
    n_buckets = int(bucket_ids.max()) + 1

    bucket_to_indices: dict[int, np.ndarray] = {
        b: np.flatnonzero(bucket_ids == b) for b in range(n_buckets)
    }

    top_k_by_bucket: dict[int, dict[int, np.ndarray]] = {}
    for i in range(n):
        per_bucket: dict[int, np.ndarray] = {}
        for b, cand in bucket_to_indices.items():
            if cand.size == 0:
                continue
            mask = cand != i
            cand_filtered = cand[mask]
            if cand_filtered.size == 0:
                continue
            sims = normalised[cand_filtered] @ normalised[i]
            order = np.argsort(-sims)[:top_k]
            per_bucket[b] = cand_filtered[order]
        top_k_by_bucket[i] = per_bucket

    return BucketIndex(
        bucket_ids=bucket_ids,
        n_buckets=n_buckets,
        top_k=top_k,
        top_k_by_bucket=top_k_by_bucket,
    )


# =====================================================================
#   Training-time sampling
# =====================================================================


def sample_seed_target_pair(
    rng: np.random.Generator,
    seed_idx: int,
    bucket_index: BucketIndex,
) -> tuple[int, bool]:
    """Sample a target index for a given seed.

    Picks a target bucket uniformly at random, then picks a corpus index
    uniformly from the precomputed top-$K$ within that bucket. Returns
    the chosen target index and a flag indicating whether the seed and
    target share a bucket (forces the identity supervision).

    If the chosen bucket is empty for this seed, the seed itself is returned
    and ``bucket_match`` is True.
    """
    target_bucket = rng.integers(0, bucket_index.n_buckets)
    seed_bucket = bucket_index.bucket_ids[seed_idx]
    candidates = bucket_index.top_k_by_bucket.get(seed_idx, {}).get(target_bucket)
    if candidates is None or len(candidates) == 0:
        return seed_idx, True
    target_idx = int(rng.choice(candidates))
    return target_idx, bool(seed_bucket == target_bucket)


# =====================================================================
#   Evaluation primitives
# =====================================================================


def taste_p_at_1(
    transformed: np.ndarray,
    corpus_embeddings: np.ndarray,
    corpus_taste: np.ndarray,
    target_taste: np.ndarray,
    *,
    epsilon: float,
) -> float:
    """Fraction of nearest-neighbour-of-transformed embeddings whose taste
    vector is within ``epsilon`` of the target taste profile.
    """
    norms_q = np.linalg.norm(transformed, axis=1, keepdims=True)
    norms_c = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)
    q = transformed / np.clip(norms_q, 1e-12, None)
    c = corpus_embeddings / np.clip(norms_c, 1e-12, None)
    sims = q @ c.T
    nn_idx = np.argmax(sims, axis=1)
    nn_taste = corpus_taste[nn_idx]
    distances = np.linalg.norm(nn_taste - target_taste, axis=1)
    return float((distances < epsilon).mean())
