"""Per-column metrics that respect the NaN mask."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sonic_taste_regressor.constants import TARGETS

METRIC_KEYS = ("pearson_r", "spearman_r", "mae", "rmse")


def _spearman_r(p: np.ndarray, t: np.ndarray) -> float:
    """Spearman rank correlation, computed as Pearson r on the average-ranked values."""
    if p.size < 2:
        return float("nan")
    p_ranks = np.argsort(np.argsort(p)).astype(float)
    t_ranks = np.argsort(np.argsort(t)).astype(float)
    p_ranks = _average_ties(p, p_ranks)
    t_ranks = _average_ties(t, t_ranks)
    if np.std(p_ranks) < 1e-8 or np.std(t_ranks) < 1e-8:
        return float("nan")
    return float(np.corrcoef(p_ranks, t_ranks)[0, 1])


def _average_ties(values: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Replace ranks of tied values with their average — matches scipy's default."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    sorted_ranks = ranks[order]
    out = sorted_ranks.copy()
    i = 0
    n = len(sorted_vals)
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j > i + 1:
            avg = sorted_ranks[i:j].mean()
            out[i:j] = avg
        i = j
    final = np.empty_like(out)
    final[order] = out
    return final


def per_column_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    target_names: Sequence[str] = TARGETS,
) -> dict[str, dict[str, float]]:
    """Compute Pearson r, MAE, RMSE per target, ignoring masked cells.

    Args:
        pred:   (N, C) float predictions.
        target: (N, C) float ground truth (cells with mask=0 are ignored).
        mask:   (N, C) {0, 1} indicating observed cells.
        target_names: column names matching the second dimension of ``pred``.

    Returns:
        ``{column_name: {"n": int, "pearson_r": float, "mae": float, "rmse": float}}``.
    """
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(
            f"shape mismatch: pred={pred.shape} target={target.shape} mask={mask.shape}",
        )
    if pred.shape[1] != len(target_names):
        raise ValueError(
            f"n_targets mismatch: pred has {pred.shape[1]} cols but target_names has {len(target_names)}",
        )

    out: dict[str, dict[str, float]] = {}
    for i, col in enumerate(target_names):
        m = mask[:, i].astype(bool)
        n = int(m.sum())
        if n < 2:
            out[col] = {"n": n, "pearson_r": float("nan"), "spearman_r": float("nan"),
                        "mae": float("nan"), "rmse": float("nan")}
            continue
        p, t = pred[m, i], target[m, i]
        mae = float(np.abs(p - t).mean())
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        if np.std(p) < 1e-8 or np.std(t) < 1e-8:
            r = float("nan")
        else:
            r = float(np.corrcoef(p, t)[0, 1])
        rho = _spearman_r(p, t)
        out[col] = {"n": n, "pearson_r": r, "spearman_r": rho, "mae": mae, "rmse": rmse}
    return out


def macro_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean metric value across targets, ignoring NaNs."""
    out: dict[str, float] = {}
    for metric in METRIC_KEYS:
        vals = [float(m[metric]) for m in metrics.values() if not np.isnan(float(m[metric]))]
        out[metric] = float(np.mean(vals)) if vals else float("nan")
    return out


def format_table(
    metrics: dict[str, dict[str, float]],
    target_names: Sequence[str] | None = None,
) -> str:
    target_names = tuple(target_names or metrics.keys())
    rows = ["target     n    Pearson r   Spearman r    MAE      RMSE"]
    for col in target_names:
        m = metrics[col]
        rho = m.get("spearman_r", float("nan"))
        rows.append(
            f"{col:<8s} {m['n']:>4d}     {m['pearson_r']:>+.3f}      {rho:>+.3f}     {m['mae']:.3f}   {m['rmse']:.3f}"
        )
    return "\n".join(rows)
