"""Stimulus-geometry and ambiguity-preservation diagnostics.

Three families of probes that complement per-stimulus error metrics:

- :func:`mahalanobis_ambiguity` -- per-taste rank correlation between
  Mahalanobis-distance-to-canonical-direction in ground-truth vs. predicted
  space (after Frommholz et al., TISMIR 2026).
- :func:`mantel_correlation` and :func:`procrustes_residual` -- relational
  geometry preservation on stimulus-stimulus distance matrices, after
  Spanio, Frezzato & Roda (SMC 2026).
- :func:`crossvalidated_cca` -- 5-fold CCA between encoder embeddings and
  the 5-D taste targets, predictive analogue of the in-sample CCA reported
  in Spanio et al. SMC 2026.

Every probe consumes a :class:`~sonic_taste_regressor.analysis.PredictionBundle`
or per-encoder cached embeddings and writes a JSON-serialisable summary.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import spearmanr

from sonic_taste_regressor.analysis import PredictionBundle


# =====================================================================
#   Helpers
# =====================================================================


def _observed_rows(targets: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Boolean mask: rows where every taste cell is observed."""
    return masks.all(axis=1).astype(bool)


def _empirical_covariance(matrix: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Empirical covariance with a small ridge to keep it invertible at small N."""
    cov = np.cov(matrix, rowvar=False, ddof=1)
    cov = cov + ridge * np.eye(cov.shape[0])
    return cov


# =====================================================================
#   Mahalanobis ambiguity probe
# =====================================================================


@dataclass
class MahalanobisResult:
    """Per-taste ambiguity preservation summary."""

    taste: str
    n: int
    spearman_rho: float
    p_value: float
    mean_gt_distance: float
    mean_pred_distance: float


def mahalanobis_ambiguity(
    bundle: PredictionBundle,
    *,
    ridge: float = 1e-3,
) -> dict[str, object]:
    """Per-taste Mahalanobis-distance ambiguity preservation.

    For each taste $c$ define the canonical pure-taste direction
    :math:`\\mathbf{e}_c \\in \\{0,1\\}^5`. Under the empirical covariance
    :math:`\\Sigma` of the observed test ground-truth vectors, compute the
    Mahalanobis distance from each test stimulus's ground-truth and predicted
    vectors to :math:`\\mathbf{e}_c`. Report the Spearman correlation between
    the two vectors of distances. A value near 1 means the model preserves
    the rank order of ``how clearly each stimulus expresses taste c''.

    Only stimuli with all five taste cells observed are used; the empirical
    covariance is estimated on those rows. ``ridge`` is added to the
    covariance diagonal for numerical stability under small N.
    """
    obs = _observed_rows(bundle.targets, bundle.masks)
    if obs.sum() < 6:
        raise ValueError(
            "Mahalanobis probe requires at least 6 fully observed stimuli; "
            f"got {obs.sum()}",
        )
    targets = bundle.targets[obs]
    preds = bundle.predictions[obs]
    cov = _empirical_covariance(targets, ridge=ridge)
    cov_inv = np.linalg.inv(cov)

    results: list[MahalanobisResult] = []
    for c, taste in enumerate(bundle.target_names):
        unit = np.zeros(len(bundle.target_names), dtype=np.float64)
        unit[c] = 1.0
        delta_gt = targets - unit
        delta_pr = preds - unit
        d_gt = np.sqrt(np.einsum("ij,jk,ik->i", delta_gt, cov_inv, delta_gt))
        d_pr = np.sqrt(np.einsum("ij,jk,ik->i", delta_pr, cov_inv, delta_pr))
        rho, p = spearmanr(d_gt, d_pr)
        results.append(MahalanobisResult(
            taste=taste,
            n=int(obs.sum()),
            spearman_rho=float(rho) if np.isfinite(rho) else float("nan"),
            p_value=float(p) if np.isfinite(p) else float("nan"),
            mean_gt_distance=float(d_gt.mean()),
            mean_pred_distance=float(d_pr.mean()),
        ))

    macro_rho = float(np.nanmean([r.spearman_rho for r in results]))
    return {
        "kind": "mahalanobis_ambiguity",
        "n_observed": int(obs.sum()),
        "ridge": float(ridge),
        "macro_spearman_rho": macro_rho,
        "per_taste": [asdict(r) for r in results],
    }


# =====================================================================
#   Mantel and Procrustes
# =====================================================================


@dataclass
class GeometryResult:
    n: int
    mantel_r: float
    mantel_p: float
    procrustes_disparity: float
    procrustes_p: float


def _pdist(matrix: np.ndarray) -> np.ndarray:
    """Compact upper-triangular distance vector."""
    n = matrix.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=np.float64)
    k = 0
    for i in range(n - 1):
        diff = matrix[i + 1 :] - matrix[i]
        out[k : k + diff.shape[0]] = np.linalg.norm(diff, axis=1)
        k += diff.shape[0]
    return out


def _full_distance(matrix: np.ndarray) -> np.ndarray:
    """Full n*n distance matrix (used by Procrustes via classical MDS)."""
    diff = matrix[:, None, :] - matrix[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _classical_mds(distance: np.ndarray, dim: int) -> np.ndarray:
    """Classical MDS embedding to ``dim`` components."""
    n = distance.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * h @ (distance ** 2) @ h
    eigvals, eigvecs = np.linalg.eigh(b)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order][:dim]
    eigvecs = eigvecs[:, order][:, :dim]
    eigvals = np.clip(eigvals, 0.0, None)
    return eigvecs * np.sqrt(eigvals)[None, :]


def _procrustes_disparity(reference: np.ndarray, target: np.ndarray) -> float:
    """Sum-of-squared-residual Procrustes disparity, normalised to [0,1]."""
    ref = reference - reference.mean(axis=0)
    tgt = target - target.mean(axis=0)
    norm_ref = np.linalg.norm(ref)
    norm_tgt = np.linalg.norm(tgt)
    if norm_ref == 0 or norm_tgt == 0:
        return float("nan")
    ref = ref / norm_ref
    tgt = tgt / norm_tgt
    u, _, vt = np.linalg.svd(tgt.T @ ref, full_matrices=False)
    rotation = u @ vt
    rotated = tgt @ rotation
    return float(((ref - rotated) ** 2).sum())


def mantel_and_procrustes(
    bundle: PredictionBundle,
    *,
    n_permutations: int = 10_000,
    rng_seed: int = 42,
) -> dict[str, object]:
    """Mantel + Procrustes on stimulus-stimulus distance matrices.

    Compares the predicted-vs-ground-truth distance matrices via Mantel
    correlation (Pearson on upper-triangular entries with row/column
    permutation null) and Procrustes disparity (after classical MDS to
    a 5-D embedding).
    """
    obs = _observed_rows(bundle.targets, bundle.masks)
    if obs.sum() < 6:
        raise ValueError("Mantel/Procrustes need >=6 fully observed stimuli")

    targets = bundle.targets[obs]
    preds = bundle.predictions[obs]
    n = targets.shape[0]
    rng = np.random.default_rng(rng_seed)

    pdist_gt = _pdist(targets)
    pdist_pr = _pdist(preds)
    if np.std(pdist_gt) == 0 or np.std(pdist_pr) == 0:
        mantel_r = float("nan")
    else:
        mantel_r = float(np.corrcoef(pdist_gt, pdist_pr)[0, 1])

    # Mantel permutation null: relabel rows of one distance matrix.
    mantel_perms = np.zeros(n_permutations)
    full_pr = _full_distance(preds)
    pdist_gt_full = pdist_gt
    for k in range(n_permutations):
        perm = rng.permutation(n)
        permuted = full_pr[perm][:, perm]
        permuted_pdist = permuted[np.triu_indices(n, k=1)]
        mantel_perms[k] = np.corrcoef(pdist_gt_full, permuted_pdist)[0, 1]
    if np.isnan(mantel_r):
        mantel_p = float("nan")
    else:
        mantel_p = float((np.abs(mantel_perms) >= abs(mantel_r)).mean())

    # Procrustes on classical MDS embeddings (5 dims).
    distance_gt = _full_distance(targets)
    distance_pr = _full_distance(preds)
    embed_gt = _classical_mds(distance_gt, dim=min(5, n - 1))
    embed_pr = _classical_mds(distance_pr, dim=min(5, n - 1))
    disparity = _procrustes_disparity(embed_gt, embed_pr)

    proc_perms = np.zeros(n_permutations)
    for k in range(n_permutations):
        perm = rng.permutation(n)
        proc_perms[k] = _procrustes_disparity(embed_gt, embed_pr[perm])
    if np.isnan(disparity):
        proc_p = float("nan")
    else:
        proc_p = float((proc_perms <= disparity).mean())

    return asdict(GeometryResult(
        n=int(obs.sum()),
        mantel_r=mantel_r,
        mantel_p=mantel_p,
        procrustes_disparity=disparity,
        procrustes_p=proc_p,
    )) | {"kind": "mantel_procrustes", "n_permutations": int(n_permutations)}


def stimulus_geometry(
    bundle: PredictionBundle,
    *,
    n_permutations: int = 10_000,
    rng_seed: int = 42,
    by_source: bool = True,
) -> dict[str, object]:
    """Run Mantel + Procrustes on the full bundle and per source."""
    overall = mantel_and_procrustes(
        bundle, n_permutations=n_permutations, rng_seed=rng_seed,
    )
    summary: dict[str, object] = {"overall": overall}
    if by_source and bundle.sources is not None:
        per_source: dict[str, object] = {}
        for source in sorted(set(bundle.sources)):
            idx = np.asarray([s == source for s in bundle.sources], dtype=bool)
            sub = PredictionBundle(
                ids=[bundle.ids[i] for i, keep in enumerate(idx) if keep],
                target_names=bundle.target_names,
                predictions=bundle.predictions[idx],
                targets=bundle.targets[idx],
                masks=bundle.masks[idx],
                split=bundle.split,
                dataset_id=bundle.dataset_id,
                label=bundle.label,
                sources=[s for s, keep in zip(bundle.sources, idx) if keep],
            )
            try:
                per_source[source] = mantel_and_procrustes(
                    sub, n_permutations=n_permutations, rng_seed=rng_seed,
                )
            except ValueError as exc:
                per_source[source] = {"error": str(exc)}
        summary["per_source"] = per_source
    return summary


# =====================================================================
#   Cross-validated CCA between embeddings and targets
# =====================================================================


def crossvalidated_cca(
    embeddings: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    *,
    n_components: int,
    n_splits: int = 5,
    rng_seed: int = 42,
) -> dict[str, object]:
    """5-fold cross-validated CCA between embeddings and 5-D targets.

    Returns the held-out canonical correlations averaged across folds.
    Spicy is typically excluded by the caller before passing ``targets``.
    """
    from sklearn.cross_decomposition import CCA
    from sklearn.model_selection import KFold

    obs = masks.all(axis=1).astype(bool)
    x = embeddings[obs]
    y = targets[obs]
    if x.shape[0] < n_splits + 1:
        raise ValueError(
            f"need at least {n_splits + 1} fully observed stimuli; got {x.shape[0]}"
        )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=rng_seed)
    canonical_rs: list[list[float]] = []
    for train_idx, test_idx in kf.split(x):
        x_tr, x_te = x[train_idx], x[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        cca = CCA(n_components=n_components, max_iter=2000)
        cca.fit(x_tr, y_tr)
        x_proj, y_proj = cca.transform(x_te, y_te)
        rs = []
        for c in range(n_components):
            xp = x_proj[:, c]
            yp = y_proj[:, c]
            if np.std(xp) == 0 or np.std(yp) == 0:
                rs.append(float("nan"))
            else:
                rs.append(float(np.corrcoef(xp, yp)[0, 1]))
        canonical_rs.append(rs)

    arr = np.asarray(canonical_rs)
    return {
        "kind": "cca",
        "n_observed": int(obs.sum()),
        "n_components": int(n_components),
        "n_splits": int(n_splits),
        "per_fold": canonical_rs,
        "mean_per_component": [float(v) for v in np.nanmean(arr, axis=0)],
        "std_per_component": [float(v) for v in np.nanstd(arr, axis=0)],
    }


# =====================================================================
#   Predictability vs reliability
# =====================================================================


def predictability_vs_reliability(
    *,
    per_target_pearson: dict[str, dict[str, float | None]],
    inter_rater: dict[str, dict[str, float]],
    sources: Iterable[str],
    targets: Iterable[str],
) -> dict[str, object]:
    """Pairs of (model r, ceiling r) per (source, taste) plus pooled correlation.

    ``per_target_pearson[source][taste] -> model r`` and
    ``inter_rater[source][taste] -> ceiling r``. Returns the per-cell pair
    list and a Spearman of one against the other.
    """
    pairs: list[dict[str, object]] = []
    for source in sources:
        for taste in targets:
            model_r = per_target_pearson.get(source, {}).get(taste)
            ceil = inter_rater.get(source, {}).get(taste)
            if model_r is None or ceil is None:
                continue
            pairs.append({
                "source": source,
                "taste": taste,
                "model_r": float(model_r),
                "ceiling_r": float(ceil),
                "ratio": float(model_r) / float(ceil) if ceil > 0 else float("nan"),
            })
    if len(pairs) < 3:
        return {"kind": "predictability_vs_reliability", "pairs": pairs,
                "spearman_rho": float("nan"), "spearman_p": float("nan")}
    model_rs = np.array([p["model_r"] for p in pairs])
    ceil_rs = np.array([p["ceiling_r"] for p in pairs])
    rho, p = spearmanr(model_rs, ceil_rs)
    return {
        "kind": "predictability_vs_reliability",
        "n_pairs": len(pairs),
        "spearman_rho": float(rho) if np.isfinite(rho) else float("nan"),
        "spearman_p": float(p) if np.isfinite(p) else float("nan"),
        "pairs": pairs,
    }


# =====================================================================
#   Markdown report helpers
# =====================================================================


def mahalanobis_report(summary: dict[str, object]) -> str:
    lines = [
        "# Mahalanobis ambiguity preservation",
        "",
        f"- N observed stimuli: {summary['n_observed']}",
        f"- Macro Spearman rho: {summary['macro_spearman_rho']:.3f}",
        "",
        "| taste | n | spearman r | p | mean d_gt | mean d_pred |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary["per_taste"]:
        lines.append(
            f"| {r['taste']} | {r['n']} | {r['spearman_rho']:.3f} | "
            f"{r['p_value']:.3g} | {r['mean_gt_distance']:.3f} | "
            f"{r['mean_pred_distance']:.3f} |",
        )
    return "\n".join(lines)


def geometry_report(summary: dict[str, object]) -> str:
    overall = summary["overall"]
    lines = [
        "# Stimulus geometry preservation (Mantel + Procrustes)",
        "",
        f"- N permutations: {overall['n_permutations']}",
        "",
        "| scope | n | Mantel r | Mantel p | Procrustes disparity | Procrustes p |",
        "|---|---:|---:|---:|---:|---:|",
        f"| overall | {overall['n']} | {overall['mantel_r']:.3f} | "
        f"{overall['mantel_p']:.3g} | {overall['procrustes_disparity']:.3f} | "
        f"{overall['procrustes_p']:.3g} |",
    ]
    if "per_source" in summary:
        for source, payload in summary["per_source"].items():
            if "error" in payload:
                lines.append(f"| {source} | -- | -- | -- | -- | error: {payload['error']} |")
            else:
                lines.append(
                    f"| {source} | {payload['n']} | {payload['mantel_r']:.3f} | "
                    f"{payload['mantel_p']:.3g} | "
                    f"{payload['procrustes_disparity']:.3f} | "
                    f"{payload['procrustes_p']:.3g} |",
                )
    return "\n".join(lines)


def cca_report(summary: dict[str, object]) -> str:
    means = summary["mean_per_component"]
    stds = summary["std_per_component"]
    lines = [
        "# Cross-validated CCA (embeddings vs taste targets)",
        "",
        f"- N observed: {summary['n_observed']}",
        f"- Folds: {summary['n_splits']}; components: {summary['n_components']}",
        "",
        "| component | mean canonical r | std |",
        "|---|---:|---:|",
    ]
    for c, (m, s) in enumerate(zip(means, stds)):
        lines.append(f"| {c + 1} | {m:.3f} | {s:.3f} |")
    return "\n".join(lines)


def predictability_report(summary: dict[str, object]) -> str:
    pairs = summary["pairs"]
    lines = [
        "# Predictability vs inter-rater reliability",
        "",
        f"- N (source, taste) pairs: {summary.get('n_pairs', len(pairs))}",
        f"- Spearman rho: {summary['spearman_rho']:.3f}, p = {summary['spearman_p']:.3g}",
        "",
        "| source | taste | model r | ceiling r | ratio |",
        "|---|---|---:|---:|---:|",
    ]
    for p in pairs:
        lines.append(
            f"| {p['source']} | {p['taste']} | {p['model_r']:.3f} | "
            f"{p['ceiling_r']:.3f} | {p['ratio']:.3f} |",
        )
    return "\n".join(lines)


# =====================================================================
#   IO convenience
# =====================================================================


def write_summary(path, payload: dict[str, object]) -> None:
    """Write the summary JSON in the project's standard layout."""
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
