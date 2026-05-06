"""Per-column metrics that respect the NaN mask."""

from __future__ import annotations

import numpy as np

from sonic_taste_regressor.constants import TARGETS


def per_column_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute Pearson r, MAE, RMSE per target, ignoring masked cells.

    Args:
        pred:   (N, C) float predictions.
        target: (N, C) float ground truth (cells with mask=0 are ignored).
        mask:   (N, C) {0, 1} indicating observed cells.

    Returns:
        ``{column_name: {"n": int, "pearson_r": float, "mae": float, "rmse": float}}``.
    """
    out: dict[str, dict[str, float]] = {}
    for i, col in enumerate(TARGETS):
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


def format_table(metrics: dict[str, dict[str, float]]) -> str:
    rows = ["target     n    Pearson r    MAE      RMSE"]
    for col in TARGETS:
        m = metrics[col]
        rows.append(
            f"{col:<8s} {m['n']:>4d}     {m['pearson_r']:>+.3f}    {m['mae']:.3f}   {m['rmse']:.3f}"
        )
    return "\n".join(rows)
