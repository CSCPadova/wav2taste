"""Linear Centered Kernel Alignment (CKA).

Implements the unbiased linear CKA from Kornblith et al. (2019),
"Similarity of Neural Network Representations Revisited".

For two embedding matrices X (N, d_X) and Y (N, d_Y) with column-mean-centered
features, linear CKA equals:

    ‖X^T Y‖_F^2 / (‖X^T X‖_F · ‖Y^T Y‖_F)

This is bounded in [0, 1], symmetric in (X, Y), and exactly 1.0 when X = Y.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _center(M: np.ndarray) -> np.ndarray:
    return M - M.mean(axis=0, keepdims=True)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two (N, d) embedding matrices."""
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"row mismatch: X has {X.shape[0]} rows, Y has {Y.shape[0]}")
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2D matrices")

    Xc = _center(X.astype(np.float64))
    Yc = _center(Y.astype(np.float64))

    xy = Xc.T @ Yc
    xx = Xc.T @ Xc
    yy = Yc.T @ Yc

    num = float(np.linalg.norm(xy, "fro") ** 2)
    den = float(np.linalg.norm(xx, "fro") * np.linalg.norm(yy, "fro"))
    if den < 1e-30:
        return float("nan")
    return num / den


def pairwise_cka(embeddings: Mapping[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Pairwise linear CKA across a dict of named embedding matrices.

    All matrices must share the same row count (same items, same order).
    Returns (names, matrix) where matrix[i, j] = CKA(embeddings[names[i]],
    embeddings[names[j]]). The diagonal is exactly 1.0 by construction (subject
    to floating-point rounding).
    """
    names = list(embeddings.keys())
    n = len(names)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            v = linear_cka(embeddings[names[i]], embeddings[names[j]])
            out[i, j] = v
            out[j, i] = v
    return names, out
