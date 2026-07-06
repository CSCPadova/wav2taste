"""NaN-aware regression losses."""

from __future__ import annotations

import torch
from torch import Tensor


def masked_mse(pred: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    """MSE that ignores cells where ``mask == 0``.

    Args:
        pred: ``(B, C)`` predictions in the same range as ``target``.
        target: ``(B, C)`` ground-truth values; positions where ``mask == 0``
            are ignored and may contain anything (typically 0).
        mask: ``(B, C)`` 1.0 where the target is observed, 0.0 otherwise.

    Returns:
        Scalar mean squared error over observed cells. Returns 0 if no
        cells are observed in the batch (avoids NaN gradients on degenerate
        batches).
    """
    sq = (pred - target).pow(2) * mask
    denom = mask.sum().clamp_min(eps)
    return sq.sum() / denom


def masked_mse_per_target(
    pred: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-8
) -> Tensor:
    """Per-target masked MSE; useful for logging which taste is hardest."""
    sq = (pred - target).pow(2) * mask
    denom = mask.sum(dim=0).clamp_min(eps)
    return sq.sum(dim=0) / denom


def weighted_masked_mse(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    weights: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Masked MSE with a per-target weight vector.

    Apply this when one column is much sparser than the others (e.g. ``spicy``
    has ~4x fewer training rows than ``sweet``). Boosting its weight prevents
    the joint loss from being dominated by the well-covered tastes.
    """
    if weights.shape[0] != target.shape[1]:
        raise ValueError(
            f"weights shape {weights.shape} != n_targets {target.shape[1]}",
        )
    w = weights.to(pred).unsqueeze(0)  # (1, C)
    sq = (pred - target).pow(2) * mask * w
    denom = (mask * w).sum().clamp_min(eps)
    return sq.sum() / denom


def freq_balanced_weights(mask: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute per-target weights inversely proportional to coverage.

    Pass the *full training set* mask (concatenated across all batches)
    to get stable weights, then freeze them for the run.
    """
    counts = mask.sum(dim=0).clamp_min(eps)
    inv = counts.mean() / counts
    return inv
