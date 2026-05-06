"""Utilities for saving predictions and computing paper analyses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from datasets import load_dataset

from sonic_taste_regressor.constants import DATASET_ID, TARGETS
from sonic_taste_regressor.metrics import METRIC_KEYS, macro_metrics, per_column_metrics


@dataclass
class PredictionBundle:
    ids: list[str]
    target_names: tuple[str, ...]
    predictions: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    split: str
    dataset_id: str = DATASET_ID
    label: str | None = None
    sources: list[str] | None = None


def bundle_metrics(bundle: PredictionBundle) -> dict[str, dict[str, float]]:
    return per_column_metrics(
        bundle.predictions,
        bundle.targets,
        bundle.masks,
        target_names=bundle.target_names,
    )


def bundle_macro_metrics(bundle: PredictionBundle) -> dict[str, float]:
    return macro_metrics(bundle_metrics(bundle))


def save_prediction_bundle(path: Path, bundle: PredictionBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.asarray(bundle.ids, dtype=str),
        target_names=np.asarray(bundle.target_names, dtype=str),
        predictions=bundle.predictions.astype(np.float32),
        targets=bundle.targets.astype(np.float32),
        masks=bundle.masks.astype(np.float32),
        split=np.asarray(bundle.split),
        dataset_id=np.asarray(bundle.dataset_id),
        label=np.asarray(bundle.label or ""),
        sources=np.asarray(bundle.sources or [], dtype=str),
    )


def load_prediction_bundle(path: Path) -> PredictionBundle:
    blob = np.load(path, allow_pickle=False)
    sources = blob["sources"].tolist()
    return PredictionBundle(
        ids=blob["ids"].tolist(),
        target_names=tuple(blob["target_names"].tolist()),
        predictions=blob["predictions"],
        targets=blob["targets"],
        masks=blob["masks"],
        split=str(blob["split"].item()),
        dataset_id=str(blob["dataset_id"].item()),
        label=str(blob["label"].item()) or None,
        sources=sources or None,
    )


@lru_cache(maxsize=None)
def source_map(dataset_id: str, split: str) -> dict[str, str]:
    ds = load_dataset(dataset_id, split="train")
    ds = ds.filter(lambda row: row["split"] == split)
    return {str(row["id"]): str(row["source"]) for row in ds}


def attach_sources(bundle: PredictionBundle) -> PredictionBundle:
    if bundle.sources is not None:
        return bundle
    mapping = source_map(bundle.dataset_id, bundle.split)
    return PredictionBundle(
        ids=bundle.ids,
        target_names=bundle.target_names,
        predictions=bundle.predictions,
        targets=bundle.targets,
        masks=bundle.masks,
        split=bundle.split,
        dataset_id=bundle.dataset_id,
        label=bundle.label,
        sources=[mapping[sid] for sid in bundle.ids],
    )


def metrics_by_source(bundle: PredictionBundle) -> dict[str, dict[str, object]]:
    enriched = attach_sources(bundle)
    assert enriched.sources is not None
    out: dict[str, dict[str, object]] = {}
    for source in sorted(set(enriched.sources)):
        idx = np.asarray([s == source for s in enriched.sources], dtype=bool)
        metrics = per_column_metrics(
            enriched.predictions[idx],
            enriched.targets[idx],
            enriched.masks[idx],
            target_names=enriched.target_names,
        )
        out[source] = {
            "n_rows": int(idx.sum()),
            "metrics": metrics,
            "macro_metrics": macro_metrics(metrics),
        }
    return out


def align_bundles(
    first: PredictionBundle,
    second: PredictionBundle,
) -> tuple[PredictionBundle, PredictionBundle]:
    if first.split != second.split:
        raise ValueError(f"split mismatch: {first.split!r} vs {second.split!r}")

    second_index = {sid: i for i, sid in enumerate(second.ids)}
    common_ids = [sid for sid in first.ids if sid in second_index]
    if not common_ids:
        raise ValueError("prediction bundles do not share any item ids")

    first_rows = [first.ids.index(sid) for sid in common_ids]
    second_rows = [second_index[sid] for sid in common_ids]
    common_targets = tuple(t for t in TARGETS if t in first.target_names and t in second.target_names)
    if not common_targets:
        raise ValueError("prediction bundles do not share any targets")

    first_cols = [first.target_names.index(t) for t in common_targets]
    second_cols = [second.target_names.index(t) for t in common_targets]

    def _slice(bundle: PredictionBundle, rows: list[int], cols: list[int]) -> PredictionBundle:
        return PredictionBundle(
            ids=[bundle.ids[i] for i in rows],
            target_names=common_targets,
            predictions=bundle.predictions[np.asarray(rows)][:, np.asarray(cols)],
            targets=bundle.targets[np.asarray(rows)][:, np.asarray(cols)],
            masks=bundle.masks[np.asarray(rows)][:, np.asarray(cols)],
            split=bundle.split,
            dataset_id=bundle.dataset_id,
            label=bundle.label,
            sources=([bundle.sources[i] for i in rows] if bundle.sources is not None else None),
        )

    return _slice(first, first_rows, first_cols), _slice(second, second_rows, second_cols)


def merge_prediction_bundles(
    bundles: Sequence[PredictionBundle],
    target_order: Sequence[str] = TARGETS,
    label: str | None = None,
) -> PredictionBundle:
    if not bundles:
        raise ValueError("expected at least one prediction bundle")
    base = bundles[0]
    id_order = list(base.ids)
    id_to_pos = {sid: i for i, sid in enumerate(id_order)}
    target_names = tuple(t for t in target_order if any(t in bundle.target_names for bundle in bundles))
    pred = np.zeros((len(id_order), len(target_names)), dtype=np.float32)
    target = np.zeros_like(pred)
    mask = np.zeros_like(pred)

    for bundle in bundles:
        if bundle.split != base.split:
            raise ValueError("all bundles must share the same split")
        row_index = [bundle.ids.index(sid) for sid in id_order]
        for name in bundle.target_names:
            out_col = target_names.index(name)
            in_col = bundle.target_names.index(name)
            pred[:, out_col] = bundle.predictions[np.asarray(row_index), in_col]
            target[:, out_col] = bundle.targets[np.asarray(row_index), in_col]
            mask[:, out_col] = bundle.masks[np.asarray(row_index), in_col]

    sources = None
    if base.sources is not None:
        sources = [base.sources[id_to_pos[sid]] for sid in id_order]

    return PredictionBundle(
        ids=id_order,
        target_names=target_names,
        predictions=pred,
        targets=target,
        masks=mask,
        split=base.split,
        dataset_id=base.dataset_id,
        label=label,
        sources=sources,
    )


def bootstrap_macro_ci(
    bundle: PredictionBundle,
    metric: str,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if metric not in METRIC_KEYS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRIC_KEYS}")
    rng = np.random.default_rng(seed)
    observed = bundle_macro_metrics(bundle)[metric]
    samples: list[float] = []
    n_rows = bundle.predictions.shape[0]
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_rows, size=n_rows)
        metrics = per_column_metrics(
            bundle.predictions[idx],
            bundle.targets[idx],
            bundle.masks[idx],
            target_names=bundle.target_names,
        )
        samples.append(macro_metrics(metrics)[metric])
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"value": observed, "ci_low": float(low), "ci_high": float(high)}


def paired_bootstrap_difference(
    first: PredictionBundle,
    second: PredictionBundle,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    first, second = align_bundles(first, second)
    rng = np.random.default_rng(seed)
    n_rows = first.predictions.shape[0]

    overall: dict[str, dict[str, float]] = {}
    per_target: dict[str, dict[str, dict[str, float]]] = {metric: {} for metric in METRIC_KEYS}
    diffs_by_metric: dict[str, list[float]] = {metric: [] for metric in METRIC_KEYS}
    target_diffs: dict[str, dict[str, list[float]]] = {
        metric: {target: [] for target in first.target_names}
        for metric in METRIC_KEYS
    }

    first_metrics = bundle_metrics(first)
    second_metrics = bundle_metrics(second)
    first_macro = macro_metrics(first_metrics)
    second_macro = macro_metrics(second_metrics)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_rows, size=n_rows)
        boot_first = per_column_metrics(
            first.predictions[idx],
            first.targets[idx],
            first.masks[idx],
            target_names=first.target_names,
        )
        boot_second = per_column_metrics(
            second.predictions[idx],
            second.targets[idx],
            second.masks[idx],
            target_names=second.target_names,
        )
        boot_first_macro = macro_metrics(boot_first)
        boot_second_macro = macro_metrics(boot_second)
        for metric in METRIC_KEYS:
            diffs_by_metric[metric].append(boot_first_macro[metric] - boot_second_macro[metric])
            for target in first.target_names:
                target_diffs[metric][target].append(boot_first[target][metric] - boot_second[target][metric])

    for metric in METRIC_KEYS:
        values = np.asarray(diffs_by_metric[metric], dtype=np.float64)
        low, high = np.percentile(values, [2.5, 97.5])
        overall[metric] = {
            "first": first_macro[metric],
            "second": second_macro[metric],
            "delta": first_macro[metric] - second_macro[metric],
            "ci_low": float(low),
            "ci_high": float(high),
            "p_value": float(2 * min((values >= 0).mean(), (values <= 0).mean())),
        }
        for target in first.target_names:
            target_values = np.asarray(target_diffs[metric][target], dtype=np.float64)
            t_low, t_high = np.percentile(target_values, [2.5, 97.5])
            per_target[metric][target] = {
                "first": first_metrics[target][metric],
                "second": second_metrics[target][metric],
                "delta": first_metrics[target][metric] - second_metrics[target][metric],
                "ci_low": float(t_low),
                "ci_high": float(t_high),
                "p_value": float(2 * min((target_values >= 0).mean(), (target_values <= 0).mean())),
            }

    return {
        "target_names": list(first.target_names),
        "first_label": first.label,
        "second_label": second.label,
        "overall": overall,
        "per_target": per_target,
    }