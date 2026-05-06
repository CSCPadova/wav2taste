"""Per-column metrics that respect the NaN mask."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sonic_taste_regressor.constants import TARGETS

METRIC_KEYS = ("pearson_r", "mae", "rmse")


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
            out[col] = {"n": n, "pearson_r": float("nan"), "mae": float("nan"), "rmse": float("nan")}
            continue
        p, t = pred[m, i], target[m, i]
        mae = float(np.abs(p - t).mean())
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        if np.std(p) < 1e-8 or np.std(t) < 1e-8:
            r = float("nan")
        else:
            r = float(np.corrcoef(p, t)[0, 1])
        out[col] = {"n": n, "pearson_r": r, "mae": mae, "rmse": rmse}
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
    rows = ["target     n    Pearson r    MAE      RMSE"]
    for col in target_names:
        m = metrics[col]
        rows.append(
            f"{col:<8s} {m['n']:>4d}     {m['pearson_r']:>+.3f}    {m['mae']:.3f}   {m['rmse']:.3f}"
        )
    return "\n".join(rows)
