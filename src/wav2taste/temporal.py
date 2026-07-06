"""Temporal-prediction architecture for taste sequences over time.

For tracks longer than 15 seconds, the regressor's natural output is a
\\emph{sequence} of 5-D taste vectors --- one per non-overlapping 15 s
chunk of the song --- not a single pooled vector. This module implements
the architecture and dataset machinery for that setup.

Components:

- :class:`TasteSequenceDataset` -- loads the FMA-extended cache produced
  by :mod:`wav2taste.fma_cache` and serves per-track
  ``(embeddings, targets, masks, [genre_top_level, echonest])`` tuples,
  where each tensor has a leading time axis of length $K$ (number of
  chunks for that track).
- :func:`pad_collate_sequences` -- pads variable-length sequences in a
  batch and returns a length-tensor.
- :class:`IndependentTemporalHead` -- per-position MLP (no inter-chunk
  context). The cheapest baseline.
- :class:`TCNTemporalHead` -- 1-D temporal convolution stack with dilated
  receptive field, then per-position MLP.
- :class:`TransformerTemporalHead` -- 4-layer Transformer encoder with
  sinusoidal positional encoding, then per-position MLP.
- :func:`masked_sequence_mse` -- masked MSE summed over (time, target).

All temporal heads accept ``(B, K_max, D)`` inputs and output
``(B, K_max, n_outputs)`` predictions in ``[0, 1]``. The padding mask is
respected by the loss, not the head, so the head architecture stays
simple and the masking concern is centralized.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from wav2taste.constants import TARGETS


# =====================================================================
#   Dataset
# =====================================================================


@dataclass
class TrackSequence:
    """One track's sequence of chunk-level data."""

    track_id: int
    chunk_ids: list[str]
    embeddings: Tensor          # (K, D)
    targets: Tensor             # (K, 5)
    masks: Tensor               # (K, 5)
    genre_top_level: list[str]  # length K, all equal in practice
    echonest: Tensor            # (K, 8) -- track-level features broadcast per chunk


class TasteSequenceDataset(Dataset):
    """Per-track sequence dataset over the merged FMA-extended cache.

    Constructor args:

    - ``cache_dir``: ``<cache_root>/fma/<encoder>/`` directory (post-merge).
    - ``min_chunks``, ``max_chunks``: clip per-track sequences to this length
      range. Tracks shorter than ``min_chunks`` are dropped; tracks longer
      than ``max_chunks`` are truncated from the start (set to ``None`` to
      disable truncation).
    - ``track_filter``: optional iterable of track ids to keep.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        min_chunks: int = 1,
        max_chunks: int | None = None,
        track_filter: set[int] | None = None,
    ) -> None:
        super().__init__()
        cache_dir = Path(cache_dir)
        self.cache_dir = cache_dir
        self._embeddings: dict[str, Tensor] = torch.load(
            cache_dir / "embeddings.pt", weights_only=False,
        )
        self._targets: dict[str, Tensor] = torch.load(
            cache_dir / "targets.pt", weights_only=False,
        )
        self._masks: dict[str, Tensor] = torch.load(
            cache_dir / "masks.pt", weights_only=False,
        )
        self._genres: dict[str, str] = torch.load(
            cache_dir / "genres.pt", weights_only=False,
        )
        self._echonest: dict[str, Tensor] = torch.load(
            cache_dir / "echonest.pt", weights_only=False,
        )
        track_index_path = cache_dir / "track_index.json"
        track_index = json.loads(track_index_path.read_text())

        self.tracks: list[TrackSequence] = []
        for track_id_str, chunk_ids in track_index.items():
            if not chunk_ids:
                continue
            track_id = int(track_id_str)
            if track_filter is not None and track_id not in track_filter:
                continue
            kept_chunks = [c for c in chunk_ids if c in self._embeddings]
            if len(kept_chunks) < min_chunks:
                continue
            if max_chunks is not None and len(kept_chunks) > max_chunks:
                kept_chunks = kept_chunks[:max_chunks]
            self.tracks.append(self._build_track(track_id, kept_chunks))

        meta_path = cache_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.embedding_dim = int(meta.get("embedding_dim", 0))
            self.sample_rate = int(meta.get("sample_rate", 0))
            self.chunk_seconds = float(meta.get("chunk_seconds", 0.0))
        else:
            self.embedding_dim = (
                self.tracks[0].embeddings.shape[-1] if self.tracks else 0
            )
            self.sample_rate = 0
            self.chunk_seconds = 0.0

    def _build_track(self, track_id: int, chunk_ids: list[str]) -> TrackSequence:
        emb_list = [self._embeddings[c] for c in chunk_ids]
        tgt_list = [self._targets[c] for c in chunk_ids]
        msk_list = [self._masks[c] for c in chunk_ids]
        gen_list = [self._genres.get(c, "") for c in chunk_ids]
        ech_list = [self._echonest[c] for c in chunk_ids]
        return TrackSequence(
            track_id=track_id,
            chunk_ids=chunk_ids,
            embeddings=torch.stack(emb_list).float(),
            targets=torch.stack(tgt_list).float(),
            masks=torch.stack(msk_list).float(),
            genre_top_level=gen_list,
            echonest=torch.stack(ech_list).float(),
        )

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(self, idx: int) -> TrackSequence:
        return self.tracks[idx]


def pad_collate_sequences(batch: list[TrackSequence]) -> dict[str, Any]:
    """Pad a batch of variable-length sequences along the time axis.

    Returns a dict with:

    - ``embeddings``: ``(B, K_max, D)`` zero-padded.
    - ``targets``:    ``(B, K_max, 5)`` zero-padded.
    - ``masks``:      ``(B, K_max, 5)`` zero-padded (so padded positions are
      naturally excluded from masked losses regardless of their target value).
    - ``length``:     ``(B,)`` int tensor of true sequence lengths.
    - ``track_ids``:  list[int] of length B.
    - ``echonest``:   ``(B, K_max, 8)`` zero-padded, but every position in the
      same track shares the same per-track features.
    """
    if not batch:
        raise ValueError("pad_collate_sequences received an empty batch")
    k_max = max(t.embeddings.shape[0] for t in batch)
    d = batch[0].embeddings.shape[1]
    n_targets = batch[0].targets.shape[1]
    n_echonest = batch[0].echonest.shape[1]

    embeddings = torch.zeros(len(batch), k_max, d, dtype=torch.float32)
    targets = torch.zeros(len(batch), k_max, n_targets, dtype=torch.float32)
    masks = torch.zeros(len(batch), k_max, n_targets, dtype=torch.float32)
    echonest = torch.zeros(len(batch), k_max, n_echonest, dtype=torch.float32)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    track_ids: list[int] = []

    for i, t in enumerate(batch):
        k = t.embeddings.shape[0]
        embeddings[i, :k] = t.embeddings
        targets[i, :k] = t.targets
        masks[i, :k] = t.masks
        echonest[i, :k] = t.echonest
        lengths[i] = k
        track_ids.append(t.track_id)

    return {
        "embeddings": embeddings,
        "targets": targets,
        "masks": masks,
        "echonest": echonest,
        "length": lengths,
        "track_ids": track_ids,
    }


# =====================================================================
#   Temporal heads
# =====================================================================


class IndependentTemporalHead(nn.Module):
    """Per-position MLP head; no inter-chunk context.

    The temporal sequence emerges only by stacking independent per-chunk
    predictions. Cheapest baseline; serves as the floor that any
    sequence-aware variant must beat to be worth its extra capacity.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_outputs: int = len(TARGETS),
        hidden: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.mlp(x))


class TCNTemporalHead(nn.Module):
    """1-D dilated temporal CNN + per-position MLP.

    The TCN's receptive field grows exponentially with depth, so a
    4-layer stack with dilations $\\{1,2,4,8\\}$ already covers $\\sim 30$
    positions of context (roughly 7.5 minutes at 15 s/chunk).
    """

    def __init__(
        self,
        embedding_dim: int,
        n_outputs: int = len(TARGETS),
        hidden: int = 256,
        n_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(embedding_dim, hidden)
        layers: list[nn.Module] = []
        for i in range(n_layers):
            dilation = 2 ** i
            pad = (kernel_size - 1) * dilation
            layers.append(nn.Sequential(
                nn.Conv1d(
                    hidden, hidden,
                    kernel_size=kernel_size,
                    padding=pad,
                    dilation=dilation,
                ),
                _CausalCrop(pad),
                nn.GELU(),
                nn.Dropout(dropout),
            ))
        self.tcn = nn.Sequential(*layers)
        self.out = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, K, D). Project to hidden, transpose to (B, hidden, K) for Conv1d.
        h = self.input_proj(x).transpose(1, 2)
        h = self.tcn(h).transpose(1, 2)  # back to (B, K, hidden)
        return torch.sigmoid(self.out(h))


class _CausalCrop(nn.Module):
    """Crop the right edge of a 1D convolution output for causal padding."""

    def __init__(self, crop: int) -> None:
        super().__init__()
        self.crop = crop

    def forward(self, x: Tensor) -> Tensor:
        if self.crop <= 0:
            return x
        return x[..., : -self.crop]


class TransformerTemporalHead(nn.Module):
    """Sinusoidal positional encoding + Transformer encoder + per-position MLP.

    Designed for 5--80-position sequences. ``key_padding_mask`` is passed
    through so attention does not look at zero-padded chunks.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_outputs: int = len(TARGETS),
        hidden: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.2,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(embedding_dim, hidden)
        self.register_buffer(
            "positional", _sinusoidal_positional_encoding(max_len, hidden),
            persistent=False,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        h = self.input_proj(x)
        k = h.shape[1]
        h = h + self.positional[:k].unsqueeze(0)
        key_padding_mask = None
        if lengths is not None:
            arange = torch.arange(k, device=h.device).unsqueeze(0)
            key_padding_mask = arange >= lengths.unsqueeze(1)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        return torch.sigmoid(self.out(h))


def _sinusoidal_positional_encoding(max_len: int, dim: int) -> Tensor:
    pe = torch.zeros(max_len, dim)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32)
        * (-math.log(10_000.0) / dim),
    )
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe


# =====================================================================
#   Loss
# =====================================================================


def masked_sequence_mse(
    predictions: Tensor,
    targets: Tensor,
    masks: Tensor,
    lengths: Tensor | None = None,
) -> Tensor:
    """Masked MSE over (time, target).

    All three tensors are ``(B, K_max, 5)``. Padded positions are
    excluded by their mask being zero. ``lengths`` is accepted for API
    symmetry with the Transformer head but is redundant given the mask.
    """
    assert predictions.shape == targets.shape == masks.shape
    diff = (predictions - targets) ** 2
    weighted = diff * masks
    denom = masks.sum().clamp_min(1.0)
    return weighted.sum() / denom


def smoothness_penalty(
    predictions: Tensor,
    lengths: Tensor,
) -> Tensor:
    r"""Mean squared L2 distance between adjacent valid positions.

    Encodes the cognitive-plausibility prior that perceived taste varies
    smoothly within a piece of music: adjacent 15s chunks should not
    produce wildly different 5-D taste vectors. Defined as

    .. math::
        \mathcal{L}_\text{smooth}(\hat{\mathbf{y}}) =
        \frac{1}{B}\sum_{b=1}^{B}
        \frac{1}{K_b - 1}\sum_{t=1}^{K_b - 1}
        \|\hat{\mathbf{y}}_{b,t+1} - \hat{\mathbf{y}}_{b,t}\|_2^2.

    Tracks with $K_b \le 1$ contribute zero (denominator clamped).
    Padded positions (where lengths < t+1) are excluded.

    Returns a scalar tensor suitable for adding to ``masked_sequence_mse``
    with a tunable :math:`\lambda` coefficient.
    """
    if predictions.shape[1] < 2:
        return torch.zeros((), device=predictions.device)
    diffs = predictions[:, 1:] - predictions[:, :-1]              # (B, K-1, C)
    sq = (diffs ** 2).sum(dim=-1)                                  # (B, K-1)
    arange = torch.arange(predictions.shape[1] - 1, device=predictions.device)
    valid = arange.unsqueeze(0) < (lengths.unsqueeze(1) - 1)       # (B, K-1)
    counts = valid.sum(dim=1).clamp_min(1).float()
    per_track = (sq * valid.float()).sum(dim=1) / counts
    return per_track.mean()


def collapse_to_track_mean(
    targets: Tensor, masks: Tensor, lengths: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Collapse per-chunk targets to per-track means.

    Used in the ``track-mean`` supervision regime where we want to train
    a temporal head against weak track-level labels rather than the
    per-chunk synthetic labels (whose temporal variation may itself be
    noisy or, on FMA, AST-derived). Output broadcast: each valid chunk
    in the same track gets the same target/mask.

    Returns ``(targets_track_mean, masks_track_mean)`` of the same shape
    as the inputs.
    """
    valid = masks.float()
    summed = (targets * valid).sum(dim=1, keepdim=True)
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    track_mean = summed / denom                                    # (B, 1, C)
    track_mask = (denom > 0).float()                               # (B, 1, C)
    arange = torch.arange(targets.shape[1], device=targets.device)
    keep = arange.unsqueeze(0) < lengths.unsqueeze(1)              # (B, K)
    keep = keep.unsqueeze(-1).float()                              # (B, K, 1)
    return track_mean.expand_as(targets) * keep, track_mask.expand_as(masks) * keep


# =====================================================================
#   Per-target Pearson over flattened sequences
# =====================================================================


def per_target_pearson(
    predictions: Tensor,
    targets: Tensor,
    masks: Tensor,
) -> dict[str, float]:
    """Per-target Pearson r computed over flattened (B*K_max, 5).

    Padded positions (mask=0) are excluded.
    """
    out: dict[str, float] = {}
    pred = predictions.detach().cpu().numpy().reshape(-1, predictions.shape[-1])
    tgt = targets.detach().cpu().numpy().reshape(-1, targets.shape[-1])
    msk = masks.detach().cpu().numpy().reshape(-1, masks.shape[-1])
    for c, name in enumerate(TARGETS[: predictions.shape[-1]]):
        keep = msk[:, c] > 0
        if keep.sum() < 3:
            out[name] = float("nan")
            continue
        p = pred[keep, c]
        t = tgt[keep, c]
        if np.std(p) == 0 or np.std(t) == 0:
            out[name] = float("nan")
            continue
        out[name] = float(np.corrcoef(p, t)[0, 1])
    return out


# =====================================================================
#   Smoothness diagnostics
# =====================================================================


def ema_smooth(predictions: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    r"""Exponential moving average over the time axis of a (K, C) array.

    Inference-time post-hoc smoother. ``alpha`` is the weight on the
    current observation; lower alpha means more smoothing. Causal (one-
    sided) by default.
    """
    if predictions.size == 0:
        return predictions
    out = np.empty_like(predictions)
    out[0] = predictions[0]
    for t in range(1, predictions.shape[0]):
        out[t] = alpha * predictions[t] + (1.0 - alpha) * out[t - 1]
    return out


def savgol_smooth(
    predictions: np.ndarray, *, window: int = 5, polyorder: int = 2,
) -> np.ndarray:
    r"""Savitzky-Golay smoother along the time axis.

    Two-sided, polynomial-fit-based smoother. ``window`` must be odd and
    ``> polyorder``. Falls back to the input if the sequence is shorter
    than the window.
    """
    if predictions.shape[0] < max(window, polyorder + 2):
        return predictions
    from scipy.signal import savgol_filter

    return savgol_filter(predictions, window_length=window, polyorder=polyorder, axis=0)


def total_variation(
    sequence: Tensor,
    lengths: Tensor,
) -> Tensor:
    """Mean L2 distance between consecutive valid positions, per track.

    Returns a ``(B,)`` tensor. Tracks with $K \\le 1$ get 0.
    """
    if sequence.shape[1] < 2:
        return torch.zeros(sequence.shape[0], device=sequence.device)
    diffs = sequence[:, 1:] - sequence[:, :-1]                 # (B, K-1, 5)
    norms = diffs.norm(dim=-1)                                  # (B, K-1)
    arange = torch.arange(sequence.shape[1] - 1, device=sequence.device)
    valid = arange.unsqueeze(0) < (lengths.unsqueeze(1) - 1)    # (B, K-1)
    counts = valid.sum(dim=1).clamp_min(1)
    return (norms * valid.float()).sum(dim=1) / counts.float()


def build_temporal_head(
    variant: str,
    embedding_dim: int,
    n_outputs: int = len(TARGETS),
    *,
    hidden: int = 256,
    dropout: float = 0.2,
    n_layers: int = 4,
    n_heads: int = 4,
) -> nn.Module:
    """Factory for the three temporal-head variants."""
    if variant == "independent":
        return IndependentTemporalHead(
            embedding_dim, n_outputs=n_outputs,
            hidden=hidden, dropout=dropout,
        )
    if variant == "tcn":
        return TCNTemporalHead(
            embedding_dim, n_outputs=n_outputs,
            hidden=hidden, n_layers=n_layers, dropout=dropout,
        )
    if variant == "transformer":
        return TransformerTemporalHead(
            embedding_dim, n_outputs=n_outputs,
            hidden=hidden, n_layers=n_layers, n_heads=n_heads, dropout=dropout,
        )
    raise ValueError(f"unknown temporal head variant {variant!r}")
