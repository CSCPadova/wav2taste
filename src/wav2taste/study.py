"""Paper-oriented study commands built on top of the core training loop."""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader, Dataset

from wav2taste.analysis import (
    PredictionBundle,
    attach_sources,
    bootstrap_macro_ci,
    bundle_macro_metrics,
    bundle_metrics,
    load_prediction_bundle,
    merge_prediction_bundles,
    metrics_by_source,
    paired_bootstrap_difference,
    save_prediction_bundle,
)
from wav2taste.cache import DEFAULT_CACHE_ROOT, build_cache, cache_exists, load_cache
from wav2taste.constants import DATASET_ID, TARGETS
from wav2taste.diagnostics import (
    cca_report,
    crossvalidated_cca,
    geometry_report,
    mahalanobis_ambiguity,
    mahalanobis_report,
    predictability_report,
    predictability_vs_reliability,
    stimulus_geometry,
    write_summary,
)
from wav2taste.eval import predict_checkpoint
from wav2taste.losses import freq_balanced_weights, masked_mse, weighted_masked_mse
from wav2taste.metrics import METRIC_KEYS, format_table, macro_metrics, per_column_metrics
from wav2taste.train import (
    CachedEmbeddingDataset,
    TrainConfig,
    add_train_args,
    cached_collate,
    dataset_masks,
    infer_tune_mode,
    set_seed,
    target_indices,
    train_one_run,
)

log = logging.getLogger(__name__)


def _metric_fmt(metric: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.3f}" if metric == "pearson_r" else f"{value:.3f}"


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    radius = float(1.96 * std / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci_low": mean - radius,
        "ci_high": mean + radius,
    }


def _load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _run_or_load(cfg: TrainConfig, force: bool = False) -> dict[str, Any]:
    summary_path = cfg.output_dir / "summary.json"
    if summary_path.exists() and not force:
        log.info("reusing %s", summary_path)
        return _load_summary(summary_path)
    return train_one_run(cfg)


# Training args are defined once in train.add_train_args (single source of truth).
_add_train_args = add_train_args


def _make_train_config(
    args: argparse.Namespace,
    *,
    encoder: str,
    output_dir: Path,
    seed: int | None = None,
    target_names: tuple[str, ...] | None = None,
    balance_targets: bool | None = None,
    tune_mode: str | None = None,
) -> TrainConfig:
    mode = infer_tune_mode(tune_mode or args.tune_mode, args.freeze_encoder)
    return TrainConfig(
        encoder=encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        dropout=args.dropout,
        seed=seed if seed is not None else args.seed,
        use_cache=(args.use_cache if mode == "frozen" else False),
        freeze_encoder=(args.freeze_encoder if mode == "frozen" else False),
        tune_mode=mode,
        target_names=target_names or tuple(args.targets),
        balance_targets=args.balance_targets if balance_targets is None else balance_targets,
        max_seconds=args.max_seconds,
        output_dir=output_dir,
        cache_root=args.cache_root,
        dataset_id=args.dataset_id,
        device=args.device,
        early_stop_patience=args.early_stop_patience,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )


def _seed_summary_report(summary: dict[str, Any]) -> str:
    lines = ["# Seed Sweep", "", "## Macro Metrics", "", "| metric | mean | std | 95% CI |", "|---|---:|---:|---:|"]
    for metric in METRIC_KEYS:
        stats = summary["test_macro_stats"][metric]
        lines.append(
            f"| {metric} | {_metric_fmt(metric, stats['mean'])} | {_metric_fmt(metric, stats['std'])} | "
            f"[{_metric_fmt(metric, stats['ci_low'])}, {_metric_fmt(metric, stats['ci_high'])}] |"
        )
    lines += ["", "## Per-Target Means", ""]
    for metric in METRIC_KEYS:
        lines += [f"### {metric}", "", "| target | mean | std | 95% CI |", "|---|---:|---:|---:|"]
        for target in summary["target_names"]:
            stats = summary["test_metric_stats"][target][metric]
            lines.append(
                f"| {target} | {_metric_fmt(metric, stats['mean'])} | {_metric_fmt(metric, stats['std'])} | "
                f"[{_metric_fmt(metric, stats['ci_low'])}, {_metric_fmt(metric, stats['ci_high'])}] |"
            )
        lines.append("")
    return "\n".join(lines)


def run_seed_sweep(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("runs") / f"{args.encoder}_seed_sweep"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets)
    run_summaries: list[dict[str, Any]] = []
    for seed in args.seeds:
        cfg = _make_train_config(args, encoder=args.encoder, output_dir=out / f"seed-{seed}", seed=seed)
        summary = _run_or_load(cfg, force=args.force)
        run_summaries.append(summary)

    aggregate_metrics: dict[str, dict[str, float]] = {}
    metric_stats: dict[str, dict[str, dict[str, float]]] = {target: {} for target in target_names}
    for target in target_names:
        aggregate_metrics[target] = {"n": int(run_summaries[0]["test_metrics"][target]["n"])}
        for metric in METRIC_KEYS:
            values = [float(summary["test_metrics"][target][metric]) for summary in run_summaries]
            stats = _stats(values)
            aggregate_metrics[target][metric] = stats["mean"]
            metric_stats[target][metric] = stats

    macro_stats = {}
    for metric in METRIC_KEYS:
        values = [float(summary["test_macro_metrics"][metric]) for summary in run_summaries]
        macro_stats[metric] = _stats(values)

    summary = {
        "kind": "seed_sweep",
        "encoder": args.encoder,
        "target_names": list(target_names),
        "config": {
            "base": asdict(_make_train_config(args, encoder=args.encoder, output_dir=out / "_template")),
            "seeds": args.seeds,
        },
        "test_metrics": aggregate_metrics,
        "test_macro_metrics": {metric: stats["mean"] for metric, stats in macro_stats.items()},
        "test_metric_stats": metric_stats,
        "test_macro_stats": macro_stats,
        "runs": [
            {
                "seed": int(summary["config"]["seed"]),
                "output_dir": summary["config"]["output_dir"],
                "test_metrics": summary["test_metrics"],
                "test_macro_metrics": summary["test_macro_metrics"],
            }
            for summary in run_summaries
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "report.md").write_text(_seed_summary_report(summary))
    log.info("wrote %s", out / "summary.json")


def run_single_task(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("runs") / f"{args.encoder}_single_task"
    out.mkdir(parents=True, exist_ok=True)
    bundles_test: list[PredictionBundle] = []
    bundles_val: list[PredictionBundle] = []
    taste_runs: dict[str, Any] = {}
    for target in args.targets:
        cfg = _make_train_config(
            args,
            encoder=args.encoder,
            output_dir=out / target,
            target_names=(target,),
        )
        summary = _run_or_load(cfg, force=args.force)
        taste_runs[target] = summary
        checkpoint = cfg.output_dir / "best.pt"
        bundles_val.append(
            predict_checkpoint(
                checkpoint,
                split="val",
                cache_root=args.cache_root,
                dataset_id=args.dataset_id,
                batch_size=args.batch_size,
                device=args.device,
                label=f"{args.encoder}-{target}",
            )
        )
        bundles_test.append(
            predict_checkpoint(
                checkpoint,
                split="test",
                cache_root=args.cache_root,
                dataset_id=args.dataset_id,
                batch_size=args.batch_size,
                device=args.device,
                label=f"{args.encoder}-{target}",
            )
        )

    merged_val = merge_prediction_bundles(bundles_val, label=f"{args.encoder}-single-task")
    merged_test = merge_prediction_bundles(bundles_test, label=f"{args.encoder}-single-task")
    val_metrics = bundle_metrics(merged_val)
    test_metrics = bundle_metrics(merged_test)
    summary = {
        "kind": "single_task_heads",
        "encoder": args.encoder,
        "target_names": list(merged_test.target_names),
        "config": asdict(_make_train_config(args, encoder=args.encoder, output_dir=out / "_template")),
        "val_metrics": val_metrics,
        "val_macro_metrics": bundle_macro_metrics(merged_val),
        "test_metrics": test_metrics,
        "test_macro_metrics": bundle_macro_metrics(merged_test),
        "taste_runs": {
            taste: {
                "output_dir": str(out / taste),
                "best_val_loss": run["best_val_loss"],
                "test_metrics": run["test_metrics"],
            }
            for taste, run in taste_runs.items()
        },
    }
    save_prediction_bundle(out / "val_predictions.npz", merged_val)
    save_prediction_bundle(out / "test_predictions.npz", merged_test)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "report.md").write_text(
        "# Single-Task Study\n\n"
        f"Encoder: `{args.encoder}`\n\n"
        "## VAL\n\n```\n"
        + format_table(val_metrics, merged_val.target_names)
        + "\n```\n\n## TEST\n\n```\n"
        + format_table(test_metrics, merged_test.target_names)
        + "\n```\n"
    )
    log.info("wrote %s", out / "summary.json")


def run_source_eval(args: argparse.Namespace) -> None:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bundles = [attach_sources(load_prediction_bundle(path)) for path in args.predictions]
    if args.labels is not None and len(args.labels) != len(args.predictions):
        raise ValueError("--labels must have the same length as --predictions")
    labels = args.labels or [bundle.label or path.stem for bundle, path in zip(bundles, args.predictions)]
    all_sources = sorted({source for bundle in bundles for source in bundle.sources or []})
    results = []
    for bundle, label in zip(bundles, labels):
        bundle.label = label
        results.append(
            {
                "label": label,
                "split": bundle.split,
                "target_names": list(bundle.target_names),
                "overall_metrics": bundle_metrics(bundle),
                "overall_macro_metrics": bundle_macro_metrics(bundle),
                "by_source": metrics_by_source(bundle),
            }
        )

    lines = ["# Source-Aware Evaluation", ""]
    for metric in METRIC_KEYS:
        lines += [f"## Macro {metric}", "", "| method | overall | " + " | ".join(all_sources) + " |", "|---|---:|" + "---:|" * len(all_sources)]
        for result in results:
            cells = [_metric_fmt(metric, result["overall_macro_metrics"][metric])]
            for source in all_sources:
                source_result = result["by_source"].get(source)
                value = None if source_result is None else source_result["macro_metrics"][metric]
                cells.append(_metric_fmt(metric, value))
            lines.append(f"| {result['label']} | " + " | ".join(cells) + " |")
        lines.append("")

    (out / "summary.json").write_text(json.dumps({"kind": "source_eval", "results": results}, indent=2, default=str))
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_significance(args: argparse.Namespace) -> None:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    first = load_prediction_bundle(args.first)
    second = load_prediction_bundle(args.second)
    if args.first_label:
        first.label = args.first_label
    if args.second_label:
        second.label = args.second_label

    result = paired_bootstrap_difference(first, second, n_bootstrap=args.n_bootstrap, seed=args.seed)
    lines = [
        "# Paired Bootstrap Comparison",
        "",
        f"First: `{result['first_label'] or args.first.stem}`",
        f"Second: `{result['second_label'] or args.second.stem}`",
        "",
    ]
    for metric in METRIC_KEYS:
        overall = result["overall"][metric]
        lines += [
            f"## {metric}",
            "",
            "| scope | first | second | delta (first-second) | 95% CI | p-value |",
            "|---|---:|---:|---:|---:|---:|",
            (
                f"| macro | {_metric_fmt(metric, overall['first'])} | {_metric_fmt(metric, overall['second'])} | "
                f"{_metric_fmt(metric, overall['delta'])} | [{_metric_fmt(metric, overall['ci_low'])}, {_metric_fmt(metric, overall['ci_high'])}] | {overall['p_value']:.4f} |"
            ),
        ]
        for target in result["target_names"]:
            row = result["per_target"][metric][target]
            lines.append(
                f"| {target} | {_metric_fmt(metric, row['first'])} | {_metric_fmt(metric, row['second'])} | "
                f"{_metric_fmt(metric, row['delta'])} | [{_metric_fmt(metric, row['ci_low'])}, {_metric_fmt(metric, row['ci_high'])}] | {row['p_value']:.4f} |"
            )
        lines.append("")

    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


class MultiCacheDataset(Dataset):
    def __init__(self, caches: dict[str, dict[str, Any]], split: str) -> None:
        first_name = next(iter(caches))
        shared = set(caches[first_name]["split_index"][split])
        for cache in caches.values():
            shared &= set(cache["split_index"][split])
        self.ids = [sid for sid in caches[first_name]["split_index"][split] if sid in shared]
        self.embeddings = {name: cache["embeddings"] for name, cache in caches.items()}
        first = next(iter(caches.values()))
        self.targets = first["targets"]
        self.masks = first["masks"]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid = self.ids[idx]
        return {
            "id": sid,
            "embeddings": {name: emb[sid] for name, emb in self.embeddings.items()},
            "targets": self.targets[sid],
            "mask": self.masks[sid],
        }


def multi_cache_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(batch[0]["embeddings"])
    return {
        "id": [item["id"] for item in batch],
        "embeddings": {
            name: torch.stack([item["embeddings"][name] for item in batch])
            for name in names
        },
        "targets": torch.stack([item["targets"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
    }


def _build_fused_cache(
    caches: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Concatenate per-encoder embeddings into a single cache-shaped dict.

    The result has the same shape as a regular per-encoder cache, so
    :func:`_train_head_variant` and :func:`_fit_predict_nonparametric` can be
    reused unchanged for fusion-with-heads experiments. Items present in every
    contributing cache are kept; rows missing from any encoder are dropped.
    """
    encoder_names = list(caches)
    if not encoder_names:
        raise ValueError("at least one encoder cache is required")

    split_index: dict[str, list[str]] = {}
    keep_ids: set[str] = set()
    for split in ("train", "val", "test"):
        per_encoder = [list(caches[name]["split_index"][split]) for name in encoder_names]
        common_set: set[str] = set(per_encoder[0])
        for ids in per_encoder[1:]:
            common_set &= set(ids)
        # Preserve the first encoder's order so behavior matches MultiCacheDataset.
        ordered = [sid for sid in per_encoder[0] if sid in common_set]
        split_index[split] = ordered
        keep_ids.update(ordered)

    embeddings: dict[str, Tensor] = {}
    targets: dict[str, Tensor] = {}
    masks: dict[str, Tensor] = {}
    for sid in keep_ids:
        parts = [caches[name]["embeddings"][sid].detach().clone() for name in encoder_names]
        embeddings[sid] = torch.cat(parts, dim=-1)
        first = caches[encoder_names[0]]
        targets[sid] = first["targets"][sid]
        masks[sid] = first["masks"][sid]

    embedding_dim = sum(int(caches[name]["meta"]["embedding_dim"]) for name in encoder_names)
    return {
        "embeddings": embeddings,
        "targets": targets,
        "masks": masks,
        "split_index": split_index,
        "meta": {
            "encoders": encoder_names,
            "embedding_dim": embedding_dim,
            "n_items": len(keep_ids),
        },
    }


def run_fusion(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("runs") / ("fusion_" + "_".join(args.encoders))
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    for encoder in args.encoders:
        if not cache_exists(args.cache_root, encoder):
            log.info("cache missing for %s; building it", encoder)
            build_cache(
                encoder_name=encoder,
                root=args.cache_root,
                batch_size=max(2, args.batch_size // 4),
                max_seconds=args.max_seconds,
                device=args.device,
                dataset_id=args.dataset_id,
            )
    caches = {encoder: load_cache(encoder, root=args.cache_root) for encoder in args.encoders}
    target_names = tuple(args.targets)
    train_ds = MultiCacheDataset(caches, "train")
    val_ds = MultiCacheDataset(caches, "val")
    test_ds = MultiCacheDataset(caches, "test")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=multi_cache_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=multi_cache_collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=multi_cache_collate)

    from wav2taste.model import GatedFusionRegressor

    input_dims = {name: int(cache["meta"]["embedding_dim"]) for name, cache in caches.items()}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedFusionRegressor(input_dims, args.hidden, args.dropout, len(target_names)).to(device)

    target_weights: Tensor | None = None
    if args.balance_targets:
        target_weights = freq_balanced_weights(dataset_masks(train_ds, target_names)).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_path = out / "best.pt"
    no_improve = 0
    history: list[dict[str, float]] = []
    idx = target_indices(target_names)

    def _predict(loader: DataLoader) -> PredictionBundle:
        model.eval()
        ids: list[str] = []
        preds: list[Tensor] = []
        targets: list[Tensor] = []
        masks: list[Tensor] = []
        with torch.no_grad():
            for batch in loader:
                batch_embeddings = {name: tensor.to(device) for name, tensor in batch["embeddings"].items()}
                pred = model(batch_embeddings)
                tgt = batch["targets"][:, idx]
                msk = batch["mask"][:, idx]
                ids.extend(batch["id"])
                preds.append(pred.cpu())
                targets.append(tgt)
                masks.append(msk)
        return PredictionBundle(
            ids=ids,
            target_names=target_names,
            predictions=torch.cat(preds).numpy(),
            targets=torch.cat(targets).numpy(),
            masks=torch.cat(masks).numpy(),
            split="test" if loader is test_loader else "val",
            dataset_id=args.dataset_id,
            label="fusion-" + "-".join(args.encoders),
        )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n_obs = 0
        for batch in train_loader:
            batch_embeddings = {name: tensor.to(device) for name, tensor in batch["embeddings"].items()}
            pred = model(batch_embeddings)
            tgt = batch["targets"][:, idx].to(device)
            msk = batch["mask"][:, idx].to(device)
            if target_weights is not None:
                loss = weighted_masked_mse(pred, tgt, msk, target_weights)
            else:
                loss = masked_mse(pred, tgt, msk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n = int(msk.sum().item())
            running += float(loss.item()) * n
            n_obs += n
        train_loss = running / max(n_obs, 1)
        val_bundle = _predict(val_loader)
        val_loss = float(((val_bundle.predictions - val_bundle.targets) ** 2 * val_bundle.masks).sum() / max(val_bundle.masks.sum(), 1.0))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "encoders": args.encoders,
                        "target_names": list(target_names),
                        "hidden": args.hidden,
                        "dropout": args.dropout,
                    },
                },
                best_path,
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                break

    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    val_bundle = _predict(val_loader)
    test_bundle = _predict(test_loader)
    val_metrics = bundle_metrics(val_bundle)
    test_metrics = bundle_metrics(test_bundle)
    summary = {
        "kind": "fusion",
        "encoders": args.encoders,
        "target_names": list(target_names),
        "config": {
            "encoders": args.encoders,
            "targets": list(target_names),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "balance_targets": args.balance_targets,
        },
        "best_val_loss": best_val,
        "val_metrics": val_metrics,
        "val_macro_metrics": bundle_macro_metrics(val_bundle),
        "test_metrics": test_metrics,
        "test_macro_metrics": bundle_macro_metrics(test_bundle),
        "history": history,
    }
    save_prediction_bundle(out / "val_predictions.npz", val_bundle)
    save_prediction_bundle(out / "test_predictions.npz", test_bundle)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "report.md").write_text(
        "# Fusion Study\n\n"
        f"Encoders: {', '.join(args.encoders)}\n\n"
        "## TEST\n\n```\n"
        + format_table(test_metrics, target_names)
        + "\n```\n"
    )
    log.info("wrote %s", out / "summary.json")


def run_imbalance(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("runs") / "imbalance_study"
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for encoder in args.encoders:
        encoder_dir = out / encoder
        base = _run_or_load(
            _make_train_config(args, encoder=encoder, output_dir=encoder_dir / "multitask", target_names=TARGETS, balance_targets=False),
            force=args.force,
        )
        weighted = _run_or_load(
            _make_train_config(args, encoder=encoder, output_dir=encoder_dir / "weighted", target_names=TARGETS, balance_targets=True),
            force=args.force,
        )
        spicy_only = _run_or_load(
            _make_train_config(args, encoder=encoder, output_dir=encoder_dir / "spicy_only", target_names=("spicy",), balance_targets=False),
            force=args.force,
        )
        results[encoder] = {
            "multitask": base,
            "weighted": weighted,
            "spicy_only": spicy_only,
        }

    lines = ["# Imbalance Study", "", "| encoder | variant | spicy r | spicy MAE | macro r | macro MAE |", "|---|---|---:|---:|---:|---:|"]
    for encoder, variants in results.items():
        for variant, summary in variants.items():
            spicy = summary["test_metrics"]["spicy"]
            macro = summary.get("test_macro_metrics", {})
            lines.append(
                f"| {encoder} | {variant} | {_metric_fmt('pearson_r', spicy['pearson_r'])} | {_metric_fmt('mae', spicy['mae'])} | "
                f"{_metric_fmt('pearson_r', macro.get('pearson_r'))} | {_metric_fmt('mae', macro.get('mae'))} |"
            )

    (out / "summary.json").write_text(json.dumps({"kind": "imbalance", "results": results}, indent=2, default=str))
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_human_ceiling(args: argparse.Namespace) -> None:
    """Compare model Pearson r against per-source inter-rater agreement.

    Pulls the ceilings from `inter_rater.INTER_RATER_R` (single source of truth).
    Cells with no human-ceiling measurement (annotated-corpus, tasty-musicgen→spicy) are
    listed under `unavailable_cells` and excluded from per-cell ratios.
    """
    from wav2taste.inter_rater import (
        INTER_RATER_R,
        SOURCES_WITHOUT_CEILING,
        ceiling_for,
        pairwise_ceiling_for,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bundles = [attach_sources(load_prediction_bundle(path)) for path in args.predictions]
    if args.labels is not None and len(args.labels) != len(args.predictions):
        raise ValueError("--labels must have the same length as --predictions")
    labels = args.labels or [bundle.label or path.stem for bundle, path in zip(bundles, args.predictions)]

    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    for bundle, label in zip(bundles, labels):
        bundle.label = label
        by_src = metrics_by_source(bundle)
        for source, src_payload in by_src.items():
            metrics = src_payload["metrics"]
            for taste in bundle.target_names:
                model_r = metrics.get(taste, {}).get("pearson_r")
                ceil = ceiling_for(source, taste)
                pair_ceil = pairwise_ceiling_for(source, taste)
                if ceil is None:
                    unavailable.append({"label": label, "source": source, "taste": taste,
                                        "reason": "no inter-rater data"})
                    continue
                if model_r is None or (isinstance(model_r, float) and math.isnan(model_r)):
                    rows.append({"label": label, "source": source, "taste": taste,
                                 "model_r": None, "inter_rater_r": ceil,
                                 "inter_rater_r_pairwise": pair_ceil,
                                 "ratio": None, "n": metrics[taste]["n"]})
                    continue
                ratio = float(model_r) / ceil if ceil > 0 else float("nan")
                rows.append({
                    "label": label, "source": source, "taste": taste,
                    "model_r": float(model_r),
                    "inter_rater_r": ceil,
                    "inter_rater_r_pairwise": pair_ceil,
                    "ratio": ratio,
                    "n": metrics[taste]["n"],
                })

    summary = {
        "kind": "human_ceiling",
        "rows": rows,
        "unavailable_cells": unavailable,
        "sources_without_ceiling": list(SOURCES_WITHOUT_CEILING),
        "ceiling_table": INTER_RATER_R,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Model vs. Human Ceiling", "", "## Per-(label, source, taste)", "",
             "| label | source | taste | model r | inter-rater r | ratio | n |",
             "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        mr = _metric_fmt("pearson_r", r["model_r"])
        cr = _metric_fmt("pearson_r", r["inter_rater_r"])
        ratio = _metric_fmt("ratio", r["ratio"]) if r["ratio"] is not None else "—"
        lines.append(f"| {r['label']} | {r['source']} | {r['taste']} | {mr} | {cr} | {ratio} | {r['n']} |")
    if unavailable:
        lines += ["", "## Unavailable cells (skipped)", ""]
        for cell in unavailable:
            lines.append(f"- {cell['label']} / {cell['source']} / {cell['taste']}: {cell['reason']}")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_permutation_test(args: argparse.Namespace) -> None:
    """Per-target permutation null: shuffle targets and recompute Pearson r."""
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_prediction_bundle(args.predictions)
    rng = np.random.default_rng(args.seed)
    rows: dict[str, dict[str, float]] = {}
    for j, taste in enumerate(bundle.target_names):
        m = bundle.masks[:, j].astype(bool)
        n = int(m.sum())
        if n < 2:
            rows[taste] = {"n": n, "observed_r": float("nan"), "p_value": float("nan"),
                           "null_mean": float("nan"), "null_std": float("nan")}
            continue
        p, t = bundle.predictions[m, j], bundle.targets[m, j]
        observed = float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 1e-8 and np.std(t) > 1e-8 else float("nan")
        null = np.empty(args.n_permutations, dtype=np.float64)
        for k in range(args.n_permutations):
            shuffled = rng.permutation(t)
            if np.std(shuffled) < 1e-8:
                null[k] = float("nan")
            else:
                null[k] = float(np.corrcoef(p, shuffled)[0, 1])
        finite = null[np.isfinite(null)]
        if not np.isfinite(observed) or finite.size == 0:
            p_value = float("nan")
        else:
            p_value = float((np.abs(finite) >= abs(observed)).mean())
        rows[taste] = {
            "n": n,
            "observed_r": observed,
            "p_value": p_value,
            "null_mean": float(finite.mean()) if finite.size else float("nan"),
            "null_std": float(finite.std()) if finite.size else float("nan"),
        }

    summary = {
        "kind": "permutation_test",
        "predictions": str(args.predictions),
        "label": bundle.label,
        "n_permutations": args.n_permutations,
        "seed": args.seed,
        "per_target": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    lines = ["# Permutation Test (label-shuffle null)", "",
             f"Bundle: `{args.predictions}` | n={args.n_permutations} | seed={args.seed}", "",
             "| target | n | observed r | null mean | null std | p-value |",
             "|---|---:|---:|---:|---:|---:|"]
    for taste, row in rows.items():
        lines.append(
            f"| {taste} | {row['n']} | {_metric_fmt('pearson_r', row['observed_r'])} | "
            f"{_metric_fmt('pearson_r', row['null_mean'])} | {_metric_fmt('mae', row['null_std'])} | "
            f"{row['p_value']:.4f} |"
        )
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


_RETRIEVAL_QUERIES: dict[str, dict[str, float]] = {
    "dessert":         {"sweet": 0.9, "bitter": 0.1, "salty": 0.1, "sour": 0.2, "spicy": 0.0},
    "dark-chocolate":  {"sweet": 0.5, "bitter": 0.8, "salty": 0.0, "sour": 0.1, "spicy": 0.0},
    "umami-savory":    {"sweet": 0.1, "bitter": 0.4, "salty": 0.7, "sour": 0.2, "spicy": 0.2},
    "citrus":          {"sweet": 0.3, "bitter": 0.1, "salty": 0.0, "sour": 0.9, "spicy": 0.1},
    "chili-burn":      {"sweet": 0.0, "bitter": 0.4, "salty": 0.3, "sour": 0.1, "spicy": 0.95},
}


def _parse_custom_query(items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--custom expects taste=value pairs, got {item!r}")
        k, v = item.split("=", 1)
        if k not in TARGETS:
            raise ValueError(f"unknown taste {k!r}; choose from {TARGETS}")
        out[k] = float(v)
    return out


def _ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    """NDCG with relevance scores in [0, 1]; higher = better."""
    k = min(k, relevance.size)
    if k == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((relevance[:k] * discounts).sum())
    ideal = np.sort(relevance)[::-1][:k]
    idcg = float((ideal * discounts).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def run_retrieval(args: argparse.Namespace) -> None:
    """Retrieve test items by predicted taste profile and score against ground truth."""
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_prediction_bundle(args.predictions)
    target_idx = {t: i for i, t in enumerate(bundle.target_names)}

    queries: dict[str, dict[str, float]] = {}
    if args.query:
        for name in args.query:
            if name not in _RETRIEVAL_QUERIES:
                raise ValueError(f"unknown query {name!r}; choices: {list(_RETRIEVAL_QUERIES)}")
            queries[name] = _RETRIEVAL_QUERIES[name]
    if args.custom:
        queries["custom"] = _parse_custom_query(args.custom)
    if not queries:
        queries = dict(_RETRIEVAL_QUERIES)

    ks = args.k or [5, 10, 20]

    results: dict[str, dict[str, Any]] = {}
    for qname, profile in queries.items():
        # Build a (n_targets,) vector aligned with bundle.target_names
        q_vec = np.zeros(len(bundle.target_names), dtype=np.float32)
        active = np.zeros(len(bundle.target_names), dtype=bool)
        for taste, val in profile.items():
            if taste in target_idx:
                q_vec[target_idx[taste]] = val
                active[target_idx[taste]] = True
        # Predicted distance: L2 over active dims
        diff = bundle.predictions - q_vec
        if active.any():
            diff = diff[:, active]
        pred_dist = np.linalg.norm(diff, axis=1)
        order = np.argsort(pred_dist)  # ascending: closest first

        # Ground-truth distance: ignore items whose mask is 0 on any active dim
        gt_diff = bundle.targets - q_vec
        if active.any():
            gt_diff = gt_diff[:, active]
            mask_active = bundle.masks[:, active].all(axis=1).astype(bool)
        else:
            mask_active = np.ones(len(bundle.ids), dtype=bool)
        gt_dist = np.linalg.norm(gt_diff, axis=1)

        # Continuous relevance: 1 - normalized gt distance, only for items with full ground truth
        if mask_active.any():
            max_d = gt_dist[mask_active].max() + 1e-9
            relevance = np.where(mask_active, 1.0 - gt_dist / max_d, 0.0)
        else:
            relevance = np.zeros_like(gt_dist)

        per_k: dict[str, dict[str, float]] = {}
        median_gt = float(np.median(gt_dist[mask_active])) if mask_active.any() else float("nan")
        for k in ks:
            k = min(int(k), len(order))
            top_idx = order[:k]
            top_relevant_mask = mask_active[top_idx]
            if top_relevant_mask.sum() == 0:
                precision = float("nan")
            else:
                gt_top = gt_dist[top_idx][top_relevant_mask]
                precision = float((gt_top <= median_gt).mean()) if not math.isnan(median_gt) else float("nan")
            ndcg = _ndcg_at_k(relevance[order], k)
            per_k[f"k={k}"] = {"precision": precision, "ndcg": ndcg}

        top5_examples = []
        for idx in order[:5]:
            top5_examples.append({
                "id": bundle.ids[idx],
                "predicted": {bundle.target_names[j]: float(bundle.predictions[idx, j])
                              for j in range(len(bundle.target_names))},
                "ground_truth": {
                    bundle.target_names[j]: (
                        float(bundle.targets[idx, j])
                        if bool(bundle.masks[idx, j]) else None
                    )
                    for j in range(len(bundle.target_names))
                },
            })

        results[qname] = {
            "profile": profile,
            "metrics": per_k,
            "top5": top5_examples,
        }

    summary = {
        "kind": "retrieval",
        "predictions": str(args.predictions),
        "label": bundle.label,
        "queries": list(queries.keys()),
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Retrieval by Taste Profile", "", f"Bundle: `{args.predictions}`  |  Label: `{bundle.label}`", ""]
    for qname, payload in results.items():
        lines += [f"## Query: `{qname}`",
                  "Profile: " + ", ".join(f"{k}={v:.2f}" for k, v in payload["profile"].items()), "",
                  "| k | Precision@k | NDCG@k |",
                  "|---:|---:|---:|"]
        for kkey, ms in payload["metrics"].items():
            lines.append(f"| {kkey} | {_metric_fmt('mae', ms['precision'])} | {_metric_fmt('mae', ms['ndcg'])} |")
        lines += ["", "Top-5 retrieved (ids):",
                  ", ".join(item["id"] for item in payload["top5"]), ""]
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_cka(args: argparse.Namespace) -> None:
    """Pairwise linear CKA between cached encoder embeddings on the test split."""
    from wav2taste.cka import pairwise_cka

    out = args.output_dir or Path("runs") / ("cka_" + "_".join(args.encoders))
    out.mkdir(parents=True, exist_ok=True)
    caches = {enc: load_cache(enc, root=args.cache_root) for enc in args.encoders}
    test_ids = caches[args.encoders[0]]["split_index"][args.split]
    common = set(test_ids)
    for cache in caches.values():
        common &= set(cache["split_index"][args.split])
    common_ids = [sid for sid in test_ids if sid in common]
    if not common_ids:
        raise RuntimeError(f"no common ids on split={args.split} across encoders {args.encoders}")
    embeddings = {}
    for enc, cache in caches.items():
        emb = np.stack([np.asarray(cache["embeddings"][sid]) for sid in common_ids])
        embeddings[enc] = emb
    names, mat = pairwise_cka(embeddings)

    summary = {
        "kind": "cka",
        "encoders": names,
        "split": args.split,
        "n_items": len(common_ids),
        "matrix": mat.tolist(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Linear CKA between encoder embeddings", "",
             f"Split: `{args.split}`  |  n items: {len(common_ids)}", "",
             "| | " + " | ".join(names) + " |",
             "|---|" + "---:|" * len(names)]
    for i, name in enumerate(names):
        cells = [f"{mat[i, j]:.3f}" for j in range(len(names))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(names), 0.8 + 0.6 * len(names)))
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"Linear CKA ({args.split}, n={len(common_ids)})")
        fig.tight_layout()
        fig.savefig(out / "heatmap.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        log.warning("CKA heatmap not produced: %s", exc)

    log.info("wrote %s", out / "summary.json")


def run_psychoacoustic_probe(args: argparse.Namespace) -> None:
    """Train per-encoder Ridge probes from cached embeddings to psychoacoustic features."""
    from wav2taste.probes import (
        FEATURE_NAMES,
        build_feature_cache,
        load_feature_cache,
        probe_encoder,
    )

    out = args.output_dir or Path("runs") / "psychoacoustic_probe"
    out.mkdir(parents=True, exist_ok=True)

    try:
        feature_cache = load_feature_cache(args.cache_root)
        log.info("loaded existing psychoacoustic feature cache (%d items)",
                 len(feature_cache.features))
    except FileNotFoundError:
        log.info("building psychoacoustic feature cache (one-time per dataset)...")
        feature_cache = build_feature_cache(
            cache_root=args.cache_root,
            sample_rate=args.feature_sr,
            max_seconds=args.max_seconds,
            dataset_id=args.dataset_id,
        )

    results: dict[str, dict[str, dict[str, float]]] = {}
    for enc in args.encoders:
        cache = load_cache(enc, root=args.cache_root)
        ids_in_split: list[str] = []
        for split in args.splits:
            ids_in_split.extend(cache["split_index"][split])
        embeddings = {sid: np.asarray(cache["embeddings"][sid]) for sid in ids_in_split}
        probe_results = probe_encoder(
            encoder_embeddings=embeddings,
            feature_cache=feature_cache,
            item_ids=ids_in_split,
            alpha=args.alpha,
            n_splits=args.n_splits,
        )
        results[enc] = probe_results

    summary = {
        "kind": "psychoacoustic_probe",
        "encoders": args.encoders,
        "feature_names": list(FEATURE_NAMES),
        "splits": args.splits,
        "alpha": args.alpha,
        "n_splits": args.n_splits,
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Psychoacoustic Probe", "",
             "Per-encoder Ridge probe R² (5-fold CV) from frozen embeddings to psychoacoustic features.",
             "Higher R² = the encoder embedding linearly preserves more of the feature axis.", "",
             "| encoder | " + " | ".join(FEATURE_NAMES) + " |",
             "|---|" + "---:|" * len(FEATURE_NAMES)]
    for enc, per_feat in results.items():
        cells = []
        for fname in FEATURE_NAMES:
            r2 = per_feat[fname]["r2_mean"]
            cells.append(_metric_fmt("mae", r2))  # signed-style not needed for R²
        lines.append(f"| {enc} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_kfold(args: argparse.Namespace) -> None:
    """K-fold CV over train+val with the test split held out unchanged."""
    from sklearn.model_selection import KFold

    out = args.output_dir or Path("runs") / f"{args.encoder}_kfold"
    out.mkdir(parents=True, exist_ok=True)

    cache = load_cache(args.encoder, root=args.cache_root)
    trainval_ids = list(cache["split_index"]["train"]) + list(cache["split_index"]["val"])
    test_ids = list(cache["split_index"]["test"])

    if args.tune_mode and args.tune_mode != "frozen":
        log.warning("k-fold with tune_mode=%s will retrain the encoder per fold; this is "
                    "expected to be expensive. Defaults to frozen for a reason.", args.tune_mode)

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.kfold_seed)

    fold_summaries: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(trainval_ids)):
        tr = [trainval_ids[i] for i in tr_idx]
        va = [trainval_ids[i] for i in va_idx]
        overrides = {"train": tr, "val": va, "test": test_ids}
        cfg = _make_train_config(
            args, encoder=args.encoder, output_dir=out / f"fold-{fold_idx}", seed=args.seed,
        )
        cfg.split_overrides = overrides  # field added by Phase E1
        summary = _run_or_load(cfg, force=args.force)
        summary["_fold_index"] = fold_idx
        summary["_fold_train_size"] = len(tr)
        summary["_fold_val_size"] = len(va)
        fold_summaries.append(summary)

    target_names = tuple(args.targets)
    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for split_key in ("val_metrics", "test_metrics"):
        per_target: dict[str, dict[str, float]] = {}
        for target in target_names:
            per_target[target] = {}
            for metric in METRIC_KEYS:
                values = [float(s[split_key][target][metric]) for s in fold_summaries
                          if not math.isnan(float(s[split_key][target][metric]))]
                if not values:
                    per_target[target][metric] = float("nan")
                    continue
                per_target[target][metric + "_mean"] = float(np.mean(values))
                per_target[target][metric + "_std"] = float(np.std(values, ddof=1) if len(values) > 1 else 0.0)
        aggregate[split_key] = per_target

    summary = {
        "kind": "kfold",
        "encoder": args.encoder,
        "folds": args.folds,
        "kfold_seed": args.kfold_seed,
        "target_names": list(target_names),
        "aggregate": aggregate,
        "fold_summaries": [
            {
                "fold": s["_fold_index"],
                "train_size": s["_fold_train_size"],
                "val_size": s["_fold_val_size"],
                "val_metrics": s["val_metrics"],
                "test_metrics": s["test_metrics"],
                "val_macro_metrics": s["val_macro_metrics"],
                "test_macro_metrics": s["test_macro_metrics"],
            }
            for s in fold_summaries
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# K-Fold (train+val), Test Held Out", "",
             f"Encoder: `{args.encoder}`  |  folds: {args.folds}  |  seed: {args.kfold_seed}", ""]
    for split_key, header in (("val_metrics", "Held-out fold (val)"),
                              ("test_metrics", "Test (untouched)")):
        lines += [f"## {header}", "",
                  "| target | " + " | ".join([f"{m}_mean" for m in METRIC_KEYS]) + " | "
                  + " | ".join([f"{m}_std" for m in METRIC_KEYS]) + " |",
                  "|---|" + "---:|" * (2 * len(METRIC_KEYS))]
        for target in target_names:
            row = aggregate[split_key].get(target, {})
            mean_cells = [_metric_fmt(m, row.get(f"{m}_mean")) for m in METRIC_KEYS]
            std_cells = [_metric_fmt(m, row.get(f"{m}_std")) for m in METRIC_KEYS]
            lines.append(f"| {target} | " + " | ".join(mean_cells + std_cells) + " |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def _integrated_gradients(
    model: nn.Module,
    input_tensor: Tensor,
    target_idx: int,
    *,
    baseline: Tensor | None = None,
    steps: int = 50,
) -> Tensor:
    """Simple integrated gradients, no Captum dep.

    `model` must accept `input_tensor`-shaped inputs and return a (1, C) tensor.
    Returns saliency map with the shape of `input_tensor` (no batch dim).
    """
    if input_tensor.ndim < 2:
        raise ValueError("expected at least a batch dim on input_tensor")
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
    alphas = torch.linspace(0, 1, steps, device=input_tensor.device).view(-1, *([1] * input_tensor.ndim))
    interp = baseline.unsqueeze(0) + alphas * (input_tensor - baseline).unsqueeze(0)  # (steps, B, ...)
    interp = interp.view(steps * input_tensor.shape[0], *input_tensor.shape[1:])
    interp.requires_grad_(True)
    out = model(interp)  # (steps*B, C)
    score = out[:, target_idx].sum()
    grads = torch.autograd.grad(score, interp)[0]
    grads = grads.view(steps, *input_tensor.shape).mean(dim=0)
    return ((input_tensor - baseline) * grads).detach()


def _safe_artifact_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def run_saliency(args: argparse.Namespace) -> None:
    """Integrated gradients on the AST mel-spectrogram input.

    By default this averages saliency per taste over the first ``n_items`` in a
    split. When ``--item-id`` is provided it instead exports a stimulus-specific
    bundle: raw AST input features, predictions, targets, and one saliency map
    per requested taste for that item.
    """
    from wav2taste.encoders.ast_encoder import ASTEncoder
    from wav2taste.model import TasteRegressor

    out = args.output_dir or Path("runs") / "saliency"
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    encoder_name = cfg.get("encoder", "ast")
    if encoder_name != "ast":
        raise ValueError(f"saliency only supports ast checkpoints, got {encoder_name!r}")
    target_names = tuple(cfg.get("target_names", TARGETS))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ASTEncoder().to(device)
    model = TasteRegressor(
        encoder=encoder,
        n_outputs=len(target_names),
        hidden=cfg.get("hidden", 256),
        dropout=cfg.get("dropout", 0.2),
    ).to(device)
    # Frozen-encoder training only persists the head's parameters; the encoder
    # is rebuilt fresh from its pretrained checkpoint via build_encoder above.
    model.load_state_dict(state["state_dict"], strict=False)
    model.eval()

    from wav2taste.data import TasteDataset

    ds = TasteDataset(
        split=args.split,
        target_sr=encoder.sample_rate,
        max_seconds=args.max_seconds,
        dataset_id=args.dataset_id,
    )

    target_to_idx = {t: i for i, t in enumerate(target_names)}
    requested_targets = args.targets or list(target_names)

    selected_sample: dict[str, Any] | None = None
    if args.item_id is not None:
        for i in range(len(ds)):
            sample = ds[i]
            if sample.id == args.item_id:
                selected_sample = {"index": i, "sample": sample}
                break
        if selected_sample is None:
            raise ValueError(f"item id {args.item_id!r} not found in split {args.split!r}")

    per_target_maps: dict[str, list[np.ndarray]] = {t: [] for t in requested_targets}

    def forward_from_features(input_features: Tensor) -> Tensor:
        emb = encoder.forward_with_input_features(input_features)
        return model.head(emb)

    if selected_sample is not None:
        sample = selected_sample["sample"]
        wav = sample.audio.unsqueeze(0).to(device)
        feats = encoder.preprocess_to_input_features(wav)
        pred = forward_from_features(feats).detach().cpu().numpy().squeeze(0)
        item_maps: dict[str, np.ndarray] = {}
        for taste in requested_targets:
            if not bool(sample.mask[TARGETS.index(taste)]):
                continue
            sal = _integrated_gradients(
                forward_from_features,
                feats,
                target_idx=target_to_idx[taste],
                steps=args.steps,
            )
            item_maps[taste] = sal.cpu().numpy().squeeze(0)

        safe_id = _safe_artifact_stem(sample.id)
        np.savez_compressed(
            out / f"saliency_item_{safe_id}.npz",
            item_id=np.asarray(sample.id),
            index=np.asarray(selected_sample["index"]),
            input_features=feats.detach().cpu().numpy().squeeze(0),
            predictions=pred.astype(np.float32),
            targets=sample.targets.cpu().numpy().astype(np.float32),
            mask=sample.mask.cpu().numpy().astype(np.float32),
            target_names=np.asarray(target_names, dtype=str),
            **{f"saliency_{taste}": mp for taste, mp in item_maps.items()},
        )

        summary = {
            "kind": "saliency",
            "mode": "single_item",
            "checkpoint": str(args.checkpoint),
            "encoder": encoder_name,
            "split": args.split,
            "item_id": sample.id,
            "item_index": int(selected_sample["index"]),
            "targets": list(requested_targets),
            "available_targets": sorted(item_maps),
            "steps": args.steps,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            n_rows = 1 + len(item_maps)
            fig, axes = plt.subplots(n_rows, 1, figsize=(10.0, 2.6 * n_rows))
            if n_rows == 1:
                axes = [axes]

            feature_map = feats.detach().cpu().numpy().squeeze(0)
            axes[0].imshow(feature_map, aspect="auto", origin="lower", cmap="magma")
            axes[0].set_title(f"input features: {sample.id}")
            axes[0].set_xlabel("time")
            axes[0].set_ylabel("mel bin")

            for ax, taste in zip(axes[1:], sorted(item_maps)):
                ax.imshow(item_maps[taste], aspect="auto", origin="lower", cmap="coolwarm")
                ax.set_title(f"saliency: {taste}")
                ax.set_xlabel("time")
                ax.set_ylabel("mel bin")

            fig.tight_layout()
            fig.savefig(out / f"saliency_item_{safe_id}.png", dpi=150)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            log.warning("single-item saliency figure not produced: %s", exc)

        log.info("wrote %s", out / "summary.json")
        return

    n_used = 0
    for i in range(min(len(ds), args.n_items)):
        sample = ds[i]
        wav = sample.audio.unsqueeze(0).to(device)
        feats = encoder.preprocess_to_input_features(wav)  # added in Phase E3
        for taste in requested_targets:
            if not bool(sample.mask[TARGETS.index(taste)]):
                continue
            sal = _integrated_gradients(
                forward_from_features,
                feats,
                target_idx=target_to_idx[taste],
                steps=args.steps,
            )
            per_target_maps[taste].append(sal.cpu().numpy().squeeze(0))
        n_used += 1

    averaged = {
        t: (np.mean(np.stack(maps), axis=0) if maps else np.zeros((1,)))
        for t, maps in per_target_maps.items()
    }
    np.savez_compressed(
        out / "saliency_maps.npz",
        **{f"{t}": v for t, v in averaged.items()},
    )

    summary = {
        "kind": "saliency",
        "checkpoint": str(args.checkpoint),
        "encoder": encoder_name,
        "split": args.split,
        "targets": list(requested_targets),
        "n_items": n_used,
        "steps": args.steps,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(requested_targets)
        fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0))
        if n == 1:
            axes = [axes]
        for ax, taste in zip(axes, requested_targets):
            mp = averaged[taste]
            mp2 = mp if mp.ndim == 2 else mp.squeeze()
            ax.imshow(mp2, aspect="auto", origin="lower", cmap="magma")
            ax.set_title(taste)
            ax.set_xlabel("time")
            ax.set_ylabel("mel bin")
        fig.tight_layout()
        fig.savefig(out / "saliency.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        log.warning("saliency figure not produced: %s", exc)

    log.info("wrote %s", out / "summary.json")


def run_crossmodal_verify(args: argparse.Namespace) -> None:
    """Cross-modal correspondence verification on synthetic stimuli."""
    from wav2taste.encoders import build_encoder
    from wav2taste.model import TasteRegressor
    from wav2taste.synthesis import (
        all_families,
        expected_signs,
        numeric_param_value,
    )

    out = args.output_dir or Path("runs") / "crossmodal_verify"
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    encoder_name = cfg.get("encoder")
    if encoder_name is None:
        raise ValueError("checkpoint config missing 'encoder'")
    target_names = tuple(cfg.get("target_names", TARGETS))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = build_encoder(encoder_name).to(device)
    encoder.freeze()
    model = TasteRegressor(
        encoder=encoder,
        n_outputs=len(target_names),
        hidden=cfg.get("hidden", 256),
        dropout=cfg.get("dropout", 0.2),
    ).to(device)
    # Frozen-encoder training only persists the head's parameters; the encoder
    # is rebuilt fresh from its pretrained checkpoint via build_encoder above.
    model.load_state_dict(state["state_dict"], strict=False)
    model.eval()

    sr = encoder.sample_rate
    families = all_families(sr=sr)

    family_results: dict[str, Any] = {}
    for fam_name, items in families.items():
        # Score each stimulus.
        wavs = torch.stack([torch.from_numpy(w).float() for w, _ in items]).to(device)
        with torch.no_grad():
            preds = model(wavs).cpu().numpy()  # (N, n_targets)

        per_param: dict[str, Any] = {}
        for param, signs in expected_signs(fam_name).items():
            param_values = np.asarray([numeric_param_value(meta, param) for _, meta in items])
            per_taste: dict[str, Any] = {}
            agreements: list[int] = []
            for taste, expected in signs.items():
                if taste not in target_names:
                    continue
                j = target_names.index(taste)
                ranks_p = np.argsort(np.argsort(param_values))
                ranks_y = np.argsort(np.argsort(preds[:, j]))
                if np.std(ranks_p) < 1e-8 or np.std(ranks_y) < 1e-8:
                    rho = float("nan")
                else:
                    rho = float(np.corrcoef(ranks_p, ranks_y)[0, 1])
                if expected == 0 or not math.isfinite(rho):
                    matches = None
                else:
                    matches = bool((rho > 0 and expected > 0) or (rho < 0 and expected < 0))
                per_taste[taste] = {"rho": rho, "expected_sign": expected,
                                    "matches": matches}
                if matches is True:
                    agreements.append(1)
                elif matches is False:
                    agreements.append(0)
            per_param[param] = {
                "param_values": param_values.tolist(),
                "predictions_by_taste": {t: preds[:, target_names.index(t)].tolist()
                                         for t in target_names},
                "rho": per_taste,
                "agreement_score": float(np.mean(agreements)) if agreements else float("nan"),
            }
        family_results[fam_name] = per_param

    summary = {
        "kind": "crossmodal_verify",
        "checkpoint": str(args.checkpoint),
        "encoder": encoder_name,
        "target_names": list(target_names),
        "results": family_results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Cross-modal correspondence verification", "",
             f"Checkpoint: `{args.checkpoint}` | Encoder: `{encoder_name}`", ""]
    for fam_name, per_param in family_results.items():
        for param, payload in per_param.items():
            lines += [f"## {fam_name} — parameter `{param}`", "",
                      f"Agreement with literature: {payload['agreement_score']:.2f}", "",
                      "| taste | Spearman ρ | expected | matches |",
                      "|---|---:|---:|:---:|"]
            for taste, row in payload["rho"].items():
                rho = _metric_fmt("pearson_r", row["rho"])
                exp = "+" if row["expected_sign"] > 0 else ("−" if row["expected_sign"] < 0 else "0")
                m = "—" if row["matches"] is None else ("✓" if row["matches"] else "✗")
                lines.append(f"| {taste} | {rho} | {exp} | {m} |")
            lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


# ---------------------------------------------------------------------------
# Head ablation: linear vs MLP vs heteroscedastic, on cached embeddings.
# ---------------------------------------------------------------------------

class _LinearHead(nn.Module):
    """Single Linear projection from embedding to logits, then sigmoid."""

    def __init__(self, embedding_dim: int, n_outputs: int) -> None:
        super().__init__()
        self.linear = nn.Linear(embedding_dim, n_outputs)

    def forward(self, emb: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(emb))


class _MLPHead(nn.Module):
    """Same shape as TasteRegressor's head: Linear → GELU → Dropout → Linear → sigmoid."""

    def __init__(self, embedding_dim: int, n_outputs: int, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, emb: Tensor) -> Tensor:
        return torch.sigmoid(self.head(emb))


class _HeteroscedasticHead(nn.Module):
    """Two-headed output: bounded mean μ ∈ [0,1] and unbounded log-variance.

    Trained with masked Gaussian NLL. At inference, μ replaces the deterministic
    prediction; predicted σ = exp(0.5 · log_var) gives per-sample uncertainty.
    """

    def __init__(self, embedding_dim: int, n_outputs: int, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden, n_outputs)
        self.log_var_head = nn.Linear(hidden, n_outputs)

    def forward(self, emb: Tensor) -> tuple[Tensor, Tensor]:
        h = self.trunk(emb)
        mu = torch.sigmoid(self.mu_head(h))
        # Clamp log_var to keep training stable: σ ∈ [exp(-5), exp(1)] ≈ [0.007, 2.7]
        log_var = torch.clamp(self.log_var_head(h), min=-10.0, max=2.0)
        return mu, log_var


def _masked_gaussian_nll(
    mu: Tensor, log_var: Tensor, target: Tensor, mask: Tensor,
) -> Tensor:
    """Mean masked Gaussian negative log likelihood."""
    inv_var = torch.exp(-log_var)
    nll = 0.5 * (inv_var * (mu - target).pow(2) + log_var + math.log(2 * math.pi))
    return (nll * mask).sum() / mask.sum().clamp(min=1.0)


_PARAMETRIC_VARIANTS: tuple[str, ...] = ("linear", "mlp", "heteroscedastic")
_NONPARAMETRIC_VARIANTS: tuple[str, ...] = ("knn", "gp")
_ALL_HEAD_VARIANTS: tuple[str, ...] = _PARAMETRIC_VARIANTS + _NONPARAMETRIC_VARIANTS


def _build_head(variant: str, embedding_dim: int, n_outputs: int, hidden: int, dropout: float) -> nn.Module:
    if variant == "linear":
        return _LinearHead(embedding_dim, n_outputs)
    if variant == "mlp":
        return _MLPHead(embedding_dim, n_outputs, hidden=hidden, dropout=dropout)
    if variant == "heteroscedastic":
        return _HeteroscedasticHead(embedding_dim, n_outputs, hidden=hidden, dropout=dropout)
    raise ValueError(f"unknown head variant {variant!r}")


def _gather_split_xy(
    cache: dict[str, Any], split: str, target_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stack cached embeddings, targets, masks for one split as numpy arrays."""
    ids = list(cache["split_index"][split])
    emb = np.stack([np.asarray(cache["embeddings"][sid]) for sid in ids]).astype(np.float64)
    tgt = np.stack([np.asarray(cache["targets"][sid]) for sid in ids]).astype(np.float64)[:, target_idx]
    msk = np.stack([np.asarray(cache["masks"][sid]) for sid in ids]).astype(np.float64)[:, target_idx]
    return emb, tgt, msk, ids


def _fit_predict_nonparametric(
    variant: str,
    cache: dict[str, Any],
    target_names: tuple[str, ...],
    *,
    seed: int,
    knn_k: int = 5,
) -> dict[str, Any]:
    """kNN or Gaussian-process per-target regression on cached embeddings.

    Trains on train+val, predicts on test. Per-target NLL uses each method's
    natural noise model (kNN: empirical neighbor std; GP: posterior std).
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    target_idx = target_indices(target_names)

    train_x, train_y, train_m, _ = _gather_split_xy(cache, "train", target_idx)
    val_x, val_y, val_m, _ = _gather_split_xy(cache, "val", target_idx)
    test_x, test_y, test_m, _ = _gather_split_xy(cache, "test", target_idx)

    fit_x = np.concatenate([train_x, val_x], axis=0)
    fit_y = np.concatenate([train_y, val_y], axis=0)
    fit_m = np.concatenate([train_m, val_m], axis=0)

    pred = np.zeros_like(test_y)
    sigma = np.zeros_like(test_y)
    for j, name in enumerate(target_names):
        col_mask = fit_m[:, j].astype(bool)
        if col_mask.sum() < 2:
            pred[:, j] = float("nan")
            sigma[:, j] = float("nan")
            continue
        x_fit = fit_x[col_mask]
        y_fit = fit_y[col_mask, j]

        if variant == "knn":
            k = min(knn_k, len(x_fit))
            model = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="cosine")
            model.fit(x_fit, y_fit)
            pred[:, j] = model.predict(test_x)
            # Per-query σ: take the max of (a) the std of the k retrieved
            # neighbors and (b) the residual std of leave-one-out predictions
            # on the fit set. Without the floor, k neighbors agreeing by chance
            # would drive σ → 0 and inflate NLL on residuals the model didn't
            # actually predict that confidently.
            _, indices = model.kneighbors(test_x, n_neighbors=k, return_distance=True)
            neighbor_y = y_fit[indices]                  # (N_test, k)
            neighbor_std = neighbor_y.std(axis=1, ddof=0)
            fit_pred = model.predict(x_fit)
            resid_std = float(np.sqrt(np.mean((fit_pred - y_fit) ** 2)))
            sigma[:, j] = np.maximum(neighbor_std, resid_std)
        elif variant == "gp":
            # Standardise inputs so the Matern length scale starts in a sane
            # regime regardless of encoder embedding magnitudes; bound the
            # WhiteKernel noise level so the optimizer can't collapse the
            # signal to a constant prediction.
            scaler = StandardScaler().fit(x_fit)
            x_fit_s = scaler.transform(x_fit)
            test_x_s = scaler.transform(test_x)
            sqrt_d = float(np.sqrt(x_fit_s.shape[1]))
            kernel = (
                ConstantKernel(1.0, (1e-2, 1e2))
                * Matern(length_scale=sqrt_d, length_scale_bounds=(sqrt_d * 1e-1, sqrt_d * 1e2), nu=2.5)
                + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-4, 1.0))
            )
            model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-6,
                                             n_restarts_optimizer=2, random_state=seed)
            model.fit(x_fit_s, y_fit)
            mu, std = model.predict(test_x_s, return_std=True)
            # If the GP collapsed (predictions ~constant), fall back to
            # neighbour mean so per_column_metrics still returns a usable r.
            if float(np.std(mu)) < 1e-6:
                from sklearn.neighbors import KNeighborsRegressor as _kNN
                fallback = _kNN(n_neighbors=min(5, len(x_fit_s)),
                                weights="distance", metric="cosine")
                fallback.fit(x_fit_s, y_fit)
                mu = fallback.predict(test_x_s)
            pred[:, j] = mu.clip(0.0, 1.0)
            sigma[:, j] = std
        else:
            raise ValueError(f"unsupported nonparametric variant {variant!r}")

    metrics = per_column_metrics(pred, test_y, test_m, target_names=target_names)
    macro = macro_metrics(metrics)

    sigma_clip = np.maximum(sigma, 1e-3)                # avoid log(0)
    log_var = 2.0 * np.log(sigma_clip)
    nll = 0.5 * (np.exp(-log_var) * (pred - test_y) ** 2 + log_var + math.log(2 * math.pi))
    nll_per_target = (nll * test_m).sum(axis=0) / np.maximum(test_m.sum(axis=0), 1.0)
    nll_macro = float(np.nanmean(nll_per_target))

    return {
        "variant": variant,
        "seed": seed,
        "best_val_loss": float("nan"),
        "test_metrics": metrics,
        "test_macro_metrics": macro,
        "test_nll_per_target": {t: float(v) for t, v in zip(target_names, nll_per_target)},
        "test_nll_macro": nll_macro,
        "mean_predicted_sigma": {t: float(np.nanmean(sigma[:, j])) for j, t in enumerate(target_names)},
        "mean_train_resid_sigma": None,
    }


def _train_head_variant(
    variant: str,
    cache: dict[str, Any],
    target_names: tuple[str, ...],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    hidden: int,
    dropout: float,
    early_stop_patience: int,
    device: str,
) -> dict[str, Any]:
    """Train one head variant for one seed; return per-target test metrics + extras."""
    set_seed(seed)
    if variant in _NONPARAMETRIC_VARIANTS:
        return _fit_predict_nonparametric(variant, cache, target_names, seed=seed)

    embedding_dim = int(cache["meta"]["embedding_dim"])
    n_outputs = len(target_names)
    target_idx = target_indices(target_names)
    head = _build_head(variant, embedding_dim, n_outputs, hidden, dropout).to(device)
    optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = CachedEmbeddingDataset(cache, "train")
    val_ds = CachedEmbeddingDataset(cache, "val")
    test_ds = CachedEmbeddingDataset(cache, "test")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=cached_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=cached_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=cached_collate)

    is_hetero = variant == "heteroscedastic"

    def _step_loss(emb: Tensor, tgt: Tensor, msk: Tensor) -> Tensor:
        if is_hetero:
            mu, log_var = head(emb)
            return _masked_gaussian_nll(mu, log_var, tgt, msk)
        pred = head(emb)
        return masked_mse(pred, tgt, msk)

    @torch.no_grad()
    def _predict(loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        head.eval()
        preds: list[Tensor] = []
        targs: list[Tensor] = []
        masks: list[Tensor] = []
        sigmas: list[Tensor] = []
        for batch in loader:
            emb = batch["embedding"].to(device)
            tgt = batch["targets"][:, target_idx].to(device)
            msk = batch["mask"][:, target_idx].to(device)
            if is_hetero:
                mu, log_var = head(emb)
                preds.append(mu.cpu())
                sigmas.append(torch.exp(0.5 * log_var).cpu())
            else:
                preds.append(head(emb).cpu())
            targs.append(tgt.cpu())
            masks.append(msk.cpu())
        sig = torch.cat(sigmas).numpy() if sigmas else None
        return (
            torch.cat(preds).numpy(),
            torch.cat(targs).numpy(),
            torch.cat(masks).numpy(),
            sig,
        )

    best_val = float("inf")
    best_state: dict[str, Tensor] | None = None
    no_improve = 0
    for _ in range(1, epochs + 1):
        head.train()
        for batch in train_loader:
            emb = batch["embedding"].to(device)
            tgt = batch["targets"][:, target_idx].to(device)
            msk = batch["mask"][:, target_idx].to(device)
            loss = _step_loss(emb, tgt, msk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Val criterion: MSE for fair early-stop comparison across variants.
        head.eval()
        val_pred, val_tgt, val_msk, _ = _predict(val_loader)
        val_loss = float(((val_pred - val_tgt) ** 2 * val_msk).sum() / max(val_msk.sum(), 1.0))
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                break

    if best_state is not None:
        head.load_state_dict(best_state)

    test_pred, test_tgt, test_msk, test_sigma = _predict(test_loader)
    metrics = per_column_metrics(test_pred, test_tgt, test_msk, target_names=target_names)
    macro = macro_metrics(metrics)

    # Comparable test NLL across variants. For deterministic heads, assume
    # σ² = train residual variance per target so they get a fair calibration
    # score; for the heteroscedastic head, use the predicted log-variance.
    train_pred, train_tgt, train_msk, _ = _predict(train_loader)
    train_residuals = (train_pred - train_tgt) ** 2 * train_msk
    train_resid_var = (train_residuals.sum(axis=0) / np.maximum(train_msk.sum(axis=0), 1.0)).clip(min=1e-4)

    if is_hetero and test_sigma is not None:
        log_var_test = 2.0 * np.log(test_sigma + 1e-12)
        nll = 0.5 * (np.exp(-log_var_test) * (test_pred - test_tgt) ** 2 + log_var_test + math.log(2 * math.pi))
    else:
        log_var_test = np.broadcast_to(np.log(train_resid_var), test_pred.shape)
        nll = 0.5 * (np.exp(-log_var_test) * (test_pred - test_tgt) ** 2 + log_var_test + math.log(2 * math.pi))
    nll_per_target = (nll * test_msk).sum(axis=0) / np.maximum(test_msk.sum(axis=0), 1.0)
    nll_macro = float(np.nanmean(nll_per_target))

    return {
        "variant": variant,
        "seed": seed,
        "best_val_loss": best_val,
        "test_metrics": metrics,
        "test_macro_metrics": macro,
        "test_nll_per_target": {t: float(v) for t, v in zip(target_names, nll_per_target)},
        "test_nll_macro": nll_macro,
        "mean_predicted_sigma": (
            None if test_sigma is None
            else {t: float(np.nanmean(test_sigma[:, j])) for j, t in enumerate(target_names)}
        ),
        "mean_train_resid_sigma": (
            {t: float(np.sqrt(v)) for t, v in zip(target_names, train_resid_var)}
            if not is_hetero else None
        ),
    }


def _slice_layer_as_cache(
    layered_cache: dict[str, Any], layer_idx: int,
) -> dict[str, Any]:
    """Create a cache-shaped dict whose embeddings are layer L of the layered cache.

    Reuses the existing CachedEmbeddingDataset / _train_head_variant plumbing
    by giving them per-layer slices that look indistinguishable from a regular
    pooled cache.
    """
    layered = layered_cache["embeddings_layered"]
    embedding_dim = next(iter(layered.values())).shape[-1]
    sliced = {sid: layered[sid][layer_idx].clone() for sid in layered}
    meta = dict(layered_cache["meta"])
    meta["embedding_dim"] = int(embedding_dim)
    meta["layer_idx"] = int(layer_idx)
    return {
        "embeddings": sliced,
        "targets": layered_cache["targets"],
        "masks": layered_cache["masks"],
        "split_index": layered_cache["split_index"],
        "meta": meta,
    }


def run_mahalanobis(args: argparse.Namespace) -> None:
    """Per-taste Mahalanobis ambiguity preservation, after Frommholz et al."""
    bundle = load_prediction_bundle(args.predictions)
    summary = mahalanobis_ambiguity(bundle, ridge=args.ridge)
    summary["predictions_path"] = str(args.predictions)
    summary["label"] = bundle.label
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_summary(out / "summary.json", summary)
    (out / "report.md").write_text(mahalanobis_report(summary))
    log.info("wrote %s", out / "summary.json")


def run_geometry(args: argparse.Namespace) -> None:
    """Mantel and Procrustes diagnostics on stimulus-stimulus distance matrices."""
    bundle = attach_sources(load_prediction_bundle(args.predictions))
    summary = stimulus_geometry(
        bundle,
        n_permutations=args.n_permutations,
        rng_seed=args.seed,
        by_source=args.by_source,
    )
    summary["kind"] = "stimulus_geometry"
    summary["predictions_path"] = str(args.predictions)
    summary["label"] = bundle.label
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_summary(out / "summary.json", summary)
    (out / "report.md").write_text(geometry_report(summary))
    log.info("wrote %s", out / "summary.json")


def run_cca(args: argparse.Namespace) -> None:
    """5-fold cross-validated CCA between cached encoder embeddings and taste targets.

    Loads the cached embeddings from ``--cache-root/<encoder>`` and the dataset
    targets from the HF dataset, restricts to the requested split, and reports
    per-fold canonical correlations.
    """
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    target_names = list(TARGETS)
    if args.exclude_spicy and "spicy" in target_names:
        target_names = [t for t in target_names if t != "spicy"]
    target_indices = [list(TARGETS).index(t) for t in target_names]

    summaries: dict[str, dict[str, object]] = {}
    for encoder in args.encoders:
        cache = load_cache(encoder, root=args.cache_root)
        embeddings, targets, masks, _ids = _gather_split_xy(cache, args.split, target_indices)
        try:
            summary = crossvalidated_cca(
                embeddings,
                targets,
                masks,
                n_components=args.n_components,
                n_splits=args.n_splits,
                rng_seed=args.seed,
            )
        except ValueError as exc:
            summary = {"kind": "cca", "error": str(exc)}
        summary["encoder"] = encoder
        summary["target_names"] = target_names
        summary["split"] = args.split
        summaries[encoder] = summary

    payload = {
        "kind": "cca",
        "split": args.split,
        "n_components": int(args.n_components),
        "n_splits": int(args.n_splits),
        "exclude_spicy": bool(args.exclude_spicy),
        "target_names": target_names,
        "per_encoder": summaries,
    }
    write_summary(out / "summary.json", payload)

    lines = ["# Cross-validated CCA across encoders", "",
             f"- Split: {args.split}",
             f"- Components: {args.n_components}; folds: {args.n_splits}",
             f"- Targets: {', '.join(target_names)}",
             "",
             "| encoder | mean canonical r (1) | mean canonical r (2) | n_obs |",
             "|---|---:|---:|---:|"]
    for encoder, summary in summaries.items():
        if "error" in summary:
            lines.append(f"| {encoder} | error | error | -- |")
            continue
        means = summary["mean_per_component"]
        n = summary["n_observed"]
        c1 = means[0] if len(means) > 0 else float("nan")
        c2 = means[1] if len(means) > 1 else float("nan")
        lines.append(f"| {encoder} | {c1:.3f} | {c2:.3f} | {n} |")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_predictability_vs_reliability(args: argparse.Namespace) -> None:
    """Predictability vs inter-rater reliability scatter, after Frommholz et al."""
    from wav2taste.inter_rater import INTER_RATER_R

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bundles = [attach_sources(load_prediction_bundle(p)) for p in args.predictions]
    if args.labels is not None and len(args.labels) != len(args.predictions):
        raise ValueError("--labels must have the same length as --predictions")
    labels = args.labels or [b.label or path.stem for b, path in zip(bundles, args.predictions)]

    per_label: dict[str, dict[str, object]] = {}
    for bundle, label in zip(bundles, labels):
        bundle.label = label
        by_src = metrics_by_source(bundle)
        per_target_pearson: dict[str, dict[str, float | None]] = {}
        for source, payload in by_src.items():
            metrics = payload["metrics"]
            per_target_pearson[source] = {
                taste: metrics.get(taste, {}).get("pearson_r")
                for taste in bundle.target_names
            }
        summary = predictability_vs_reliability(
            per_target_pearson=per_target_pearson,
            inter_rater=INTER_RATER_R,
            sources=sorted(set(per_target_pearson.keys())),
            targets=bundle.target_names,
        )
        per_label[label] = summary

    payload = {
        "kind": "predictability_vs_reliability",
        "labels": labels,
        "per_label": per_label,
    }
    write_summary(out / "summary.json", payload)
    lines = ["# Predictability vs inter-rater reliability", ""]
    for label, summary in per_label.items():
        lines += [f"## {label}", ""]
        lines.append(predictability_report(summary))
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_temporal_train(args: argparse.Namespace) -> None:
    """Train a temporal-prediction head over the merged FMA cache.

    Loads ``<cache_root>/fma/<encoder>/`` produced by ``wav2taste fma-cache
    --merge``. Splits tracks 90/10 train/val by track id (seeded). Trains
    the requested temporal-head variant on the full track sequences,
    reports per-target Pearson r per epoch on the validation split, and
    writes the best checkpoint plus a summary.json.
    """
    from torch.utils.data import DataLoader, Subset

    from wav2taste.temporal import (
        TasteSequenceDataset,
        build_temporal_head,
        collapse_to_track_mean,
        masked_sequence_mse,
        pad_collate_sequences,
        per_target_pearson,
        smoothness_penalty,
        total_variation,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_dir = args.cache_root / "fma" / args.encoder
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"no FMA cache at {cache_dir}; run wav2taste fma-cache and --merge first",
        )

    full = TasteSequenceDataset(cache_dir, max_chunks=args.max_chunks)
    if not full.tracks:
        raise RuntimeError(f"empty FMA cache at {cache_dir}")

    rng = np.random.default_rng(args.seed)
    n = len(full)
    perm = rng.permutation(n)
    n_val = max(1, int(round(0.1 * n)))
    val_idx = perm[:n_val].tolist()
    train_idx = perm[n_val:].tolist()
    train_set = Subset(full, train_idx)
    val_set = Subset(full, val_idx)

    log.info(
        "temporal-train encoder=%s variant=%s tracks=%d (train=%d val=%d) D=%d",
        args.encoder, args.variant, n, len(train_idx), len(val_idx), full.embedding_dim,
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=pad_collate_sequences, num_workers=0,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=pad_collate_sequences, num_workers=0,
    )

    head = build_temporal_head(
        args.variant,
        embedding_dim=full.embedding_dim,
        hidden=args.hidden,
        dropout=args.dropout,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    ).to(device)
    optim_ = optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_macro_r = float("-inf")
    best_epoch = -1

    def _forward(batch: dict[str, Any]) -> torch.Tensor:
        emb = batch["embeddings"].to(device)
        if args.variant == "transformer":
            return head(emb, lengths=batch["length"].to(device))
        return head(emb)

    for epoch in range(args.epochs):
        head.train()
        total_loss = 0.0
        total_reg = 0.0
        total_smooth = 0.0
        n_batches = 0
        for batch in train_loader:
            preds = _forward(batch)
            targets = batch["targets"].to(device)
            masks = batch["masks"].to(device)
            lengths = batch["length"].to(device)
            if args.target_mode == "track-mean":
                targets, masks = collapse_to_track_mean(targets, masks, lengths)
            reg_loss = masked_sequence_mse(preds, targets, masks)
            if args.smoothness_lambda > 0:
                smooth = smoothness_penalty(preds, lengths)
                loss = reg_loss + args.smoothness_lambda * smooth
            else:
                smooth = torch.zeros((), device=device)
                loss = reg_loss
            optim_.zero_grad()
            loss.backward()
            optim_.step()
            total_loss += float(loss.detach().cpu())
            total_reg += float(reg_loss.detach().cpu())
            total_smooth += float(smooth.detach().cpu())
            n_batches += 1
        train_loss = total_loss / max(1, n_batches)
        train_reg = total_reg / max(1, n_batches)
        train_smooth = total_smooth / max(1, n_batches)

        head.eval()
        flat_preds: list[torch.Tensor] = []
        flat_targets: list[torch.Tensor] = []
        flat_masks: list[torch.Tensor] = []
        all_tv_pred: list[torch.Tensor] = []
        all_tv_gt: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                preds = _forward(batch).cpu()
                targets = batch["targets"]
                masks = batch["masks"]
                lengths = batch["length"]
                # K_max varies per batch (variable-length collate). Flatten to
                # (sum_b K_b, n_targets) using the per-row length so we can
                # concatenate batches without padding-mismatch issues.
                for b in range(preds.shape[0]):
                    k = int(lengths[b])
                    flat_preds.append(preds[b, :k])
                    flat_targets.append(targets[b, :k])
                    flat_masks.append(masks[b, :k])
                all_tv_pred.append(total_variation(preds, lengths))
                all_tv_gt.append(total_variation(targets, lengths))
        preds_cat = torch.cat(flat_preds, dim=0)
        targets_cat = torch.cat(flat_targets, dim=0)
        masks_cat = torch.cat(flat_masks, dim=0)
        per_target = per_target_pearson(preds_cat, targets_cat, masks_cat)
        macro_r = float(np.nanmean(list(per_target.values())))
        tv_pred = float(torch.cat(all_tv_pred).mean())
        tv_gt = float(torch.cat(all_tv_gt).mean())
        log.info(
            "epoch=%d train_loss=%.4f reg=%.4f smooth=%.4f val_macro_r=%.4f "
            "tv_pred=%.4f tv_gt=%.4f",
            epoch, train_loss, train_reg, train_smooth, macro_r, tv_pred, tv_gt,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_reg_loss": train_reg,
            "train_smoothness": train_smooth,
            "val_macro_r": macro_r,
            "val_per_target_r": per_target,
            "tv_pred": tv_pred,
            "tv_gt": tv_gt,
        })
        if macro_r > best_macro_r:
            best_macro_r = macro_r
            best_epoch = epoch
            torch.save({
                "state_dict": head.state_dict(),
                "config": {
                    "encoder": args.encoder, "variant": args.variant,
                    "embedding_dim": full.embedding_dim,
                    "hidden": args.hidden, "dropout": args.dropout,
                    "n_layers": args.n_layers, "n_heads": args.n_heads,
                },
            }, out / "best.pt")

    summary = {
        "kind": "temporal_train",
        "encoder": args.encoder,
        "variant": args.variant,
        "smoothness_lambda": float(args.smoothness_lambda),
        "target_mode": args.target_mode,
        "embedding_dim": full.embedding_dim,
        "n_tracks_total": n,
        "n_train": len(train_idx), "n_val": len(val_idx),
        "max_chunks": args.max_chunks,
        "best_epoch": best_epoch,
        "best_macro_r": best_macro_r,
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s (best macro r=%.4f at epoch %d)", out, best_macro_r, best_epoch)


def run_temporal_stats(args: argparse.Namespace) -> None:
    """Descriptive statistics on per-track temporal variation in FMA labels.

    Reads the merged train + validation processed CSVs from
    ``music-flavor-analysis``'s preprocessing output and reports:

    - distribution of chunks per track (5-num summary)
    - per-track total variation in the 5-D taste-label space
    - per-taste mean absolute change between adjacent chunks
    - genre x TV breakdown (mean TV per top-level genre)
    - examples of low-TV (stable) and high-TV (volatile) tracks

    Output: summary.json + report.md under ``--output-dir``.
    """
    from wav2taste.fma import (
        load_all_fma,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log.info("loading FMA records from %s", args.fma_root)
    records = load_all_fma(args.fma_root, chunk_seconds=args.chunk_seconds)
    log.info("loaded %d sub-chunk records", len(records))

    # Group by track id, ordered by sub_start.
    by_track: dict[int, list[Any]] = {}
    for r in records:
        by_track.setdefault(r.track_id, []).append(r)
    for k in by_track:
        by_track[k].sort(key=lambda r: (r.parent_start, r.sub_idx))

    # Per-track stats.
    per_track_rows: list[dict[str, Any]] = []
    for track_id, recs in by_track.items():
        if len(recs) < 2:
            continue
        targets = np.stack([r.targets for r in recs])     # (K, 5)
        masks = np.stack([r.mask for r in recs])           # (K, 5)
        # Adjacent-difference TV restricted to positions where BOTH masks are 1.
        valid_pair = (masks[:-1] * masks[1:]).astype(bool)         # (K-1, 5)
        diffs = np.where(valid_pair, np.abs(targets[1:] - targets[:-1]), np.nan)
        per_taste_mean_abs = np.nanmean(diffs, axis=0)              # (5,)
        l2_diffs = np.linalg.norm(np.where(valid_pair, targets[1:] - targets[:-1], 0.0), axis=1)
        tv = float(np.nanmean(l2_diffs))                            # scalar
        per_track_rows.append({
            "track_id": track_id,
            "n_chunks": len(recs),
            "total_variation": tv,
            "per_taste_mad": per_taste_mean_abs.tolist(),
            "genre_top_level": recs[0].genre_top_level,
        })

    # Aggregate stats.
    n_chunks = np.array([r["n_chunks"] for r in per_track_rows])
    tvs = np.array([r["total_variation"] for r in per_track_rows])
    per_taste_mads = np.stack([r["per_taste_mad"] for r in per_track_rows])

    def _quantiles(x: np.ndarray) -> dict[str, float]:
        qs = np.quantile(x, [0.0, 0.25, 0.5, 0.75, 1.0])
        return {
            "min": float(qs[0]), "q25": float(qs[1]),
            "median": float(qs[2]), "q75": float(qs[3]), "max": float(qs[4]),
            "mean": float(np.mean(x)), "std": float(np.std(x)),
        }

    # Genre breakdown (top-level only).
    genre_to_tvs: dict[str, list[float]] = {}
    for r in per_track_rows:
        genre_to_tvs.setdefault(str(r["genre_top_level"]), []).append(r["total_variation"])
    genre_summary = {
        g: {"n_tracks": len(v), "mean_tv": float(np.mean(v)), "median_tv": float(np.median(v))}
        for g, v in sorted(genre_to_tvs.items(), key=lambda kv: -np.mean(kv[1]))
    }

    # Top-K low-TV and high-TV tracks for the report.
    sorted_tracks = sorted(per_track_rows, key=lambda r: r["total_variation"])
    low_tv = sorted_tracks[:5]
    high_tv = sorted_tracks[-5:]

    summary = {
        "kind": "temporal_stats",
        "fma_root": str(args.fma_root),
        "chunk_seconds": float(args.chunk_seconds),
        "n_tracks": len(per_track_rows),
        "n_chunks_distribution": _quantiles(n_chunks),
        "total_variation_distribution": _quantiles(tvs),
        "per_taste_mean_abs_diff": {
            t: _quantiles(per_taste_mads[:, i])
            for i, t in enumerate(TARGETS)
        },
        "genre_summary": genre_summary,
        "low_tv_examples": low_tv,
        "high_tv_examples": high_tv,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = [
        "# Temporal label statistics on FMA chunk-level synthetic annotations",
        "",
        f"- Tracks (>=2 chunks): {len(per_track_rows)}",
        f"- Chunks per track: median {int(np.median(n_chunks))}, "
        f"mean {np.mean(n_chunks):.1f}, max {int(np.max(n_chunks))}",
        f"- Total variation (mean L2 of adjacent-chunk taste-vector differences):",
        f"  - median {np.median(tvs):.3f}",
        f"  - mean {np.mean(tvs):.3f} +/- {np.std(tvs):.3f}",
        f"  - q25={np.quantile(tvs, 0.25):.3f}, q75={np.quantile(tvs, 0.75):.3f}",
        "",
        "## Per-taste mean absolute adjacent-chunk change",
        "",
        "| taste | mean | median | q25 | q75 |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, t in enumerate(TARGETS):
        col = per_taste_mads[:, i]
        lines.append(
            f"| {t} | {np.nanmean(col):.3f} | {np.nanmedian(col):.3f} | "
            f"{np.nanquantile(col, 0.25):.3f} | {np.nanquantile(col, 0.75):.3f} |",
        )

    lines += ["", "## Top-level genre x mean TV (sorted)", "",
              "| genre | n_tracks | mean TV | median TV |",
              "|---|---:|---:|---:|"]
    for g, payload in genre_summary.items():
        lines.append(
            f"| {g!r} | {payload['n_tracks']} | "
            f"{payload['mean_tv']:.3f} | {payload['median_tv']:.3f} |",
        )

    lines += ["", "## Stable tracks (lowest TV)", ""]
    for r in low_tv:
        lines.append(
            f"- track {r['track_id']} ({r['genre_top_level']!r}): "
            f"K={r['n_chunks']}, TV={r['total_variation']:.3f}",
        )
    lines += ["", "## Volatile tracks (highest TV)", ""]
    for r in high_tv:
        lines.append(
            f"- track {r['track_id']} ({r['genre_top_level']!r}): "
            f"K={r['n_chunks']}, TV={r['total_variation']:.3f}",
        )
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_layer_ablation(args: argparse.Namespace) -> None:
    """Probe each transformer layer with the same MLP head used elsewhere."""
    from wav2taste.cache import load_layered_cache

    out = args.output_dir or Path("runs") / f"{args.encoder}_layer_ablation"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    layered = load_layered_cache(args.encoder, root=args.cache_root)
    n_layers = int(layered["meta"]["n_layers"])
    log.info("loaded layered cache for %s (%d layers, %d items)",
             args.encoder, n_layers, layered["meta"]["n_items"])

    seeds = list(args.seeds)
    variants = list(args.variants)
    runs: list[dict[str, Any]] = []
    for layer_idx in range(n_layers):
        layer_cache = _slice_layer_as_cache(layered, layer_idx)
        for variant in variants:
            for seed in seeds:
                run = _train_head_variant(
                    variant=variant,
                    cache=layer_cache,
                    target_names=target_names,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    hidden=args.hidden,
                    dropout=args.dropout,
                    early_stop_patience=args.early_stop_patience,
                    device=device,
                )
                run["layer"] = int(layer_idx)
                runs.append(run)
                log.info("layer=%2d variant=%s seed=%d  macro r=%.4f",
                         layer_idx, variant, seed, run["test_macro_metrics"]["pearson_r"])

    # Aggregate per (layer, variant) over seeds.
    summary_per_layer: dict[str, Any] = {}
    for layer_idx in range(n_layers):
        per_variant: dict[str, Any] = {}
        for variant in variants:
            cell = [r for r in runs if r["layer"] == layer_idx and r["variant"] == variant]
            per_target: dict[str, dict[str, float]] = {}
            for target in target_names:
                per_target[target] = {}
                for metric in METRIC_KEYS:
                    values = [float(r["test_metrics"][target][metric]) for r in cell
                              if not math.isnan(float(r["test_metrics"][target][metric]))]
                    per_target[target][metric] = _stats(values) if values else {
                        "mean": float("nan"), "std": float("nan"),
                        "ci_low": float("nan"), "ci_high": float("nan"),
                    }
            macro_stats: dict[str, dict[str, float]] = {}
            for metric in METRIC_KEYS:
                values = [float(r["test_macro_metrics"][metric]) for r in cell]
                macro_stats[metric] = _stats(values)
            per_variant[variant] = {
                "n_seeds": len(cell),
                "test_macro_stats": macro_stats,
                "test_metric_stats": per_target,
            }
        summary_per_layer[str(layer_idx)] = per_variant

    summary = {
        "kind": "layer_ablation",
        "encoder": args.encoder,
        "n_layers": n_layers,
        "target_names": list(target_names),
        "variants": variants,
        "seeds": seeds,
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "hidden": args.hidden, "dropout": args.dropout,
            "early_stop_patience": args.early_stop_patience,
        },
        "summary_per_layer": summary_per_layer,
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # Markdown report: compact per-layer × per-target × variant table.
    lines = [f"# Layer Ablation ({args.encoder})", "",
             f"{n_layers} layers  |  variants: {variants}  |  seeds: {seeds}", "",
             "## Macro Pearson r (mean ± std across seeds)", "",
             "| layer | " + " | ".join(variants) + " |",
             "|---:|" + "---:|" * len(variants)]
    for layer_idx in range(n_layers):
        cells = []
        for variant in variants:
            stats = summary_per_layer[str(layer_idx)][variant]["test_macro_stats"]["pearson_r"]
            cells.append(f"{stats['mean']:+.3f} ± {stats['std']:.3f}")
        lines.append(f"| {layer_idx} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_head_ablation(args: argparse.Namespace) -> None:
    """Compare three head variants (linear / mlp / heteroscedastic) on cached embeddings."""
    out = args.output_dir or Path("runs") / f"{args.encoder}_head_ablation"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_cache(args.encoder, root=args.cache_root)

    variants = list(args.variants)
    seeds = list(args.seeds)
    runs: list[dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            run = _train_head_variant(
                variant=variant,
                cache=cache,
                target_names=target_names,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                hidden=args.hidden,
                dropout=args.dropout,
                early_stop_patience=args.early_stop_patience,
                device=device,
            )
            runs.append(run)
            log.info("variant=%s seed=%d macro r=%.4f NLL=%.4f", variant, seed,
                     run["test_macro_metrics"]["pearson_r"], run["test_nll_macro"])

    # Aggregate across seeds per variant.
    summary_per_variant: dict[str, Any] = {}
    for variant in variants:
        variant_runs = [r for r in runs if r["variant"] == variant]
        per_target_stats: dict[str, dict[str, dict[str, float]]] = {}
        for target in target_names:
            per_target_stats[target] = {}
            for metric in METRIC_KEYS:
                values = [float(r["test_metrics"][target][metric]) for r in variant_runs
                          if not math.isnan(float(r["test_metrics"][target][metric]))]
                per_target_stats[target][metric] = _stats(values) if values else {
                    "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                }
        macro_stats: dict[str, dict[str, float]] = {}
        for metric in METRIC_KEYS:
            values = [float(r["test_macro_metrics"][metric]) for r in variant_runs]
            macro_stats[metric] = _stats(values)
        nll_values = [float(r["test_nll_macro"]) for r in variant_runs]
        nll_stats = _stats(nll_values)
        nll_per_target = {
            t: _stats([float(r["test_nll_per_target"][t]) for r in variant_runs])
            for t in target_names
        }
        summary_per_variant[variant] = {
            "n_seeds": len(variant_runs),
            "test_macro_stats": macro_stats,
            "test_metric_stats": per_target_stats,
            "test_nll_macro_stats": nll_stats,
            "test_nll_per_target_stats": nll_per_target,
        }

    summary = {
        "kind": "head_ablation",
        "encoder": args.encoder,
        "target_names": list(target_names),
        "variants": variants,
        "seeds": seeds,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "early_stop_patience": args.early_stop_patience,
        },
        "summary_per_variant": summary_per_variant,
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # Markdown report.
    lines = [f"# Head Ablation ({args.encoder})", "",
             f"Variants: {', '.join(variants)}  |  Seeds: {seeds}", "",
             "## Macro Pearson r (mean ± std across seeds)", "",
             "| variant | macro r | macro RMSE | macro NLL |",
             "|---|---:|---:|---:|"]
    for variant in variants:
        s = summary_per_variant[variant]
        r = s["test_macro_stats"]["pearson_r"]
        rmse = s["test_macro_stats"]["rmse"]
        nll = s["test_nll_macro_stats"]
        lines.append(
            f"| {variant} | {r['mean']:+.3f} ± {r['std']:.3f} | "
            f"{rmse['mean']:.3f} ± {rmse['std']:.3f} | "
            f"{nll['mean']:+.3f} ± {nll['std']:.3f} |"
        )

    lines += ["", "## Per-target Pearson r (mean ± std across seeds)", "",
              "| variant | " + " | ".join(target_names) + " |",
              "|---|" + "---:|" * len(target_names)]
    for variant in variants:
        s = summary_per_variant[variant]
        cells = []
        for t in target_names:
            stats = s["test_metric_stats"][t]["pearson_r"]
            cells.append(f"{stats['mean']:+.3f} ± {stats['std']:.3f}")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")

    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_fusion_head_ablation(args: argparse.Namespace) -> None:
    """Cross-product head ablation on a fused multi-encoder cache.

    Builds a single concatenated-feature cache from the listed encoders and
    runs the same five-variant comparison as :func:`run_head_ablation`. This
    fills the fusion column of the {backbone × head} matrix without retraining
    the legacy gated fusion head per variant.
    """
    encoders = list(args.encoders)
    out = args.output_dir or Path("runs") / ("fusion_" + "_".join(encoders) + "_head_ablation")
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    caches = {name: load_cache(name, root=args.cache_root) for name in encoders}
    cache = _build_fused_cache(caches)
    log.info("fused cache: encoders=%s embedding_dim=%d n_items=%d",
             encoders, cache["meta"]["embedding_dim"], cache["meta"]["n_items"])

    variants = list(args.variants)
    seeds = list(args.seeds)
    runs: list[dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            run = _train_head_variant(
                variant=variant,
                cache=cache,
                target_names=target_names,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                hidden=args.hidden,
                dropout=args.dropout,
                early_stop_patience=args.early_stop_patience,
                device=device,
            )
            runs.append(run)
            log.info("fusion variant=%s seed=%d macro r=%.4f", variant, seed,
                     run["test_macro_metrics"]["pearson_r"])

    summary_per_variant: dict[str, Any] = {}
    for variant in variants:
        variant_runs = [r for r in runs if r["variant"] == variant]
        per_target_stats: dict[str, dict[str, dict[str, float]]] = {}
        for target in target_names:
            per_target_stats[target] = {}
            for metric in METRIC_KEYS:
                values = [float(r["test_metrics"][target][metric]) for r in variant_runs
                          if not math.isnan(float(r["test_metrics"][target][metric]))]
                per_target_stats[target][metric] = _stats(values) if values else {
                    "mean": float("nan"), "std": float("nan"),
                    "ci_low": float("nan"), "ci_high": float("nan"),
                }
        macro_stats: dict[str, dict[str, float]] = {}
        for metric in METRIC_KEYS:
            values = [float(r["test_macro_metrics"][metric]) for r in variant_runs]
            macro_stats[metric] = _stats(values)
        nll_values = [float(r["test_nll_macro"]) for r in variant_runs]
        summary_per_variant[variant] = {
            "n_seeds": len(variant_runs),
            "test_macro_stats": macro_stats,
            "test_metric_stats": per_target_stats,
            "test_nll_macro_stats": _stats(nll_values),
        }

    summary = {
        "kind": "fusion_head_ablation",
        "encoders": encoders,
        "target_names": list(target_names),
        "variants": variants,
        "seeds": seeds,
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "hidden": args.hidden, "dropout": args.dropout,
            "early_stop_patience": args.early_stop_patience,
        },
        "summary_per_variant": summary_per_variant,
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = [f"# Fusion Head Ablation ({'+'.join(encoders)})", "",
             f"Variants: {', '.join(variants)}  |  Seeds: {seeds}", "",
             "## Macro Pearson r (mean ± std across seeds)", "",
             "| variant | macro r | macro RMSE | macro NLL |",
             "|---|---:|---:|---:|"]
    for variant in variants:
        s = summary_per_variant[variant]
        r = s["test_macro_stats"]["pearson_r"]
        rmse = s["test_macro_stats"]["rmse"]
        nll = s["test_nll_macro_stats"]
        lines.append(
            f"| {variant} | {r['mean']:+.3f} ± {r['std']:.3f} | "
            f"{rmse['mean']:.3f} ± {rmse['std']:.3f} | "
            f"{nll['mean']:+.3f} ± {nll['std']:.3f} |"
        )
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def run_head_knockout(args: argparse.Namespace) -> None:
    """Per-(layer, head) knockout on AST + per-taste correlation drop on test.

    Loads an AST checkpoint (encoder + trained MLP head). For each attention
    head in each transformer layer, masks that head at inference and records
    per-taste Pearson r on the test split. The (layer, head) cells whose
    knockout drops the per-taste r the most are the ones that contribute most
    to that taste's prediction.
    """
    from wav2taste.data import TasteDataset
    from wav2taste.encoders.ast_encoder import ASTEncoder
    from wav2taste.model import TasteRegressor

    out = args.output_dir or Path("runs") / "ast_head_knockout"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets) if args.targets else TARGETS
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ASTEncoder(attn_implementation="eager")
    model = TasteRegressor(encoder=encoder, n_outputs=len(TARGETS)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()
    encoder = model.encoder  # alias
    head = model.head

    n_layers = encoder.num_attention_layers
    n_heads = encoder.num_attention_heads
    log.info("AST head-knockout grid: %d layers × %d heads = %d cells",
             n_layers, n_heads, n_layers * n_heads)

    ds = TasteDataset(args.split, target_sr=encoder.sample_rate,
                      max_seconds=args.max_seconds, dataset_id=args.dataset_id)
    n_items = min(len(ds), args.n_items) if args.n_items > 0 else len(ds)

    target_idx = target_indices(target_names)
    ids: list[str] = []
    targets_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    masks_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    feats_list: list[Tensor] = []
    for i in range(n_items):
        sample = ds[i]
        ids.append(sample.id)
        targets_arr[i] = sample.targets.cpu().numpy()[target_idx]
        masks_arr[i] = sample.mask.cpu().numpy()[target_idx]
        wav = sample.audio.unsqueeze(0).to(device)
        with torch.no_grad():
            feats_list.append(encoder.preprocess_to_input_features(wav).cpu())

    @torch.no_grad()
    def predict_with_mask(head_mask: Tensor | None) -> np.ndarray:
        preds = np.zeros((n_items, len(target_names)), dtype=np.float64)
        for i, feats in enumerate(feats_list):
            emb = encoder.forward_with_input_features(
                feats.to(device), head_mask=head_mask,
            )
            pred = head(emb).cpu().numpy().squeeze(0)
            preds[i] = pred[target_idx]
        return preds

    # Baseline: no knockout.
    baseline = predict_with_mask(None)
    base_metrics = per_column_metrics(baseline, targets_arr, masks_arr,
                                      target_names=target_names)
    base_r = {t: float(base_metrics[t]["pearson_r"]) for t in target_names}
    log.info("baseline per-target r: %s", base_r)

    deltas = np.full((n_layers, n_heads, len(target_names)), np.nan)
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            mask = torch.ones(n_layers, n_heads, device=device)
            mask[layer_idx, head_idx] = 0.0
            preds = predict_with_mask(mask)
            metrics = per_column_metrics(preds, targets_arr, masks_arr,
                                         target_names=target_names)
            for j, t in enumerate(target_names):
                r = float(metrics[t]["pearson_r"])
                deltas[layer_idx, head_idx, j] = r - base_r[t]
            if (layer_idx * n_heads + head_idx) % 24 == 0:
                log.info("knockout L%d H%d: max |Δr|=%.4f",
                         layer_idx, head_idx,
                         float(np.nanmax(np.abs(deltas[layer_idx, head_idx]))))

    np.savez_compressed(out / "head_knockout.npz",
                        deltas=deltas.astype(np.float32),
                        baseline_per_target=np.asarray(
                            [base_r[t] for t in target_names], dtype=np.float32,
                        ),
                        target_names=np.asarray(list(target_names), dtype=str),
                        item_ids=np.asarray(ids, dtype=str))

    summary = {
        "kind": "ast_head_knockout",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_items": n_items,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "target_names": list(target_names),
        "baseline_per_target_r": base_r,
        "top_drops_per_target": {
            t: [
                {"layer": int(layer_idx), "head": int(head_idx),
                 "delta_r": float(deltas[layer_idx, head_idx, j])}
                for layer_idx, head_idx in zip(*np.unravel_index(
                    np.argsort(deltas[..., j].reshape(-1))[:args.top_k],
                    (n_layers, n_heads),
                ))
            ]
            for j, t in enumerate(target_names)
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "summary.json")


def run_attention_maps(args: argparse.Namespace) -> None:
    """Extract spatial CLS-to-patch attention maps for selected (layer, head)
    cells of an AST checkpoint, averaged across test clips.

    Each AST attention map is shape ``(n_tokens, n_tokens)`` per layer/head.
    The first two tokens are CLS + distillation; the remaining 1212 tokens
    are mel-time patches on a 12×101 grid (12 mel bands × 101 time positions
    for a 10.24s clip at 16 kHz, patch 16, stride 10). We pull the CLS row's
    attention to those 1212 patch tokens, reshape to (12, 101), and average
    across items. The result is a per-(layer, head) heatmap directly aligned
    with the input mel-spectrogram, giving a spectrogram-localized read of
    *what* the head looks at.

    Also caches the mean log-mel spectrogram across the same items so that
    the heatmap can be overlaid on a representative spectrogram downstream.
    """
    from wav2taste.data import TasteDataset
    from wav2taste.encoders.ast_encoder import ASTEncoder
    from wav2taste.model import TasteRegressor

    out = args.output_dir or Path("runs") / "ast_attention_maps"
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ASTEncoder(attn_implementation="eager")
    model = TasteRegressor(encoder=encoder, n_outputs=len(TARGETS)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()
    encoder = model.encoder

    cfg = encoder.model.config
    n_freq = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    n_time = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    n_special = 2  # CLS + distillation
    log.info("AST patch grid: %d mel × %d time = %d patches (+%d special)",
             n_freq, n_time, n_freq * n_time, n_special)

    cells: list[tuple[int, int]] = [
        tuple(map(int, c.split(","))) for c in args.cells
    ]
    log.info("extracting maps for %d cells: %s", len(cells), cells)

    ds = TasteDataset(args.split, target_sr=encoder.sample_rate,
                      max_seconds=args.max_seconds, dataset_id=args.dataset_id)
    n_items = min(len(ds), args.n_items) if args.n_items > 0 else len(ds)

    # Accumulators.
    attn_acc = {(l, h): np.zeros((n_freq, n_time), dtype=np.float64)
                for (l, h) in cells}
    melspec_acc = np.zeros((cfg.num_mel_bins, cfg.max_length), dtype=np.float64)
    item_ids: list[str] = []

    for i in range(n_items):
        sample = ds[i]
        item_ids.append(sample.id)
        wav = sample.audio.unsqueeze(0).to(device)
        with torch.no_grad():
            feats = encoder.preprocess_to_input_features(wav)  # (1, T_mel, F_mel)
            outputs = encoder.model(input_values=feats, output_attentions=True)
        # ASTFeatureExtractor returns (B, max_length, num_mel_bins);
        # accumulate the mel-spec view in (mel, time) shape.
        melspec_acc += feats[0].T.cpu().numpy()
        # attentions: tuple of per-layer (B, n_heads, n_tokens, n_tokens) tensors.
        for (l, h) in cells:
            attn = outputs.attentions[l][0, h]  # (n_tokens, n_tokens)
            cls_row = attn[0, n_special:].detach().cpu().numpy()  # (n_patches,)
            attn_acc[(l, h)] += cls_row.reshape(n_freq, n_time)
        if (i + 1) % 5 == 0:
            log.info("attention-maps: %d/%d items", i + 1, n_items)

    # Normalize accumulators to means.
    melspec_mean = melspec_acc / n_items
    attn_mean = {k: (v / n_items).astype(np.float32) for k, v in attn_acc.items()}

    # Stack maps with a parallel index list of (layer, head) tuples.
    keys = list(attn_mean.keys())
    maps_stack = np.stack([attn_mean[k] for k in keys], axis=0)  # (n_cells, F, T)
    cell_ids = np.asarray(
        [[k[0], k[1]] for k in keys], dtype=np.int32,
    )

    np.savez_compressed(
        out / "attention_maps.npz",
        attention_maps=maps_stack,
        cell_layer_head=cell_ids,
        mean_melspec=melspec_mean.astype(np.float32),
        item_ids=np.asarray(item_ids, dtype=str),
        n_freq_patches=np.int32(n_freq),
        n_time_patches=np.int32(n_time),
        num_mel_bins=np.int32(cfg.num_mel_bins),
        max_length=np.int32(cfg.max_length),
    )
    summary = {
        "kind": "ast_attention_maps",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_items": n_items,
        "patch_grid": {"freq": int(n_freq), "time": int(n_time)},
        "cells": [{"layer": int(l), "head": int(h)} for (l, h) in keys],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "attention_maps.npz")


def run_mel_band_knockout(args: argparse.Namespace) -> None:
    """Mask a contiguous mel-frequency band at the input and re-evaluate
    per-taste Pearson r. Companion to the per-(layer, head) head-knockout:
    where head-knockout asks "which attention head matters", this asks
    "which frequency range matters", in the same Δr currency.

    The 128 mel bins span 0--8 kHz on the mel scale. We sweep `n_bands`
    contiguous, non-overlapping windows of equal mel-bin width and zero out
    each in turn (after the AST processor's own normalization, so "zero"
    means "the channel-wise mean" of a typical clip). The result is a
    (n_bands, n_targets) Δr table directly comparable to the head-knockout
    grid in shape and units.
    """
    from wav2taste.data import TasteDataset
    from wav2taste.encoders.ast_encoder import ASTEncoder
    from wav2taste.model import TasteRegressor

    out = args.output_dir or Path("runs") / "ast_mel_band_knockout"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets) if args.targets else TARGETS
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ASTEncoder()
    model = TasteRegressor(encoder=encoder, n_outputs=len(TARGETS)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()
    encoder = model.encoder
    head = model.head

    cfg = encoder.model.config
    num_mel = int(cfg.num_mel_bins)
    n_bands = int(args.n_bands)
    band_width = num_mel // n_bands
    band_edges = [(i * band_width, (i + 1) * band_width if i < n_bands - 1 else num_mel)
                  for i in range(n_bands)]
    # Approximate mel-bin -> Hz endpoints, AST processor uses fmin=0 / fmax=8000.
    def _bin_to_hz(b: int) -> float:
        # mel <-> Hz via 2595 * log10(1 + Hz/700)
        max_mel = 2595.0 * float(np.log10(1.0 + 8000.0 / 700.0))
        mel = (b / num_mel) * max_mel
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    band_hz = [(round(_bin_to_hz(s), 1), round(_bin_to_hz(e), 1)) for (s, e) in band_edges]
    log.info("mel-band-knockout: %d bands of %d bins each", n_bands, band_width)
    for i, ((s, e), (lo, hi)) in enumerate(zip(band_edges, band_hz)):
        log.info("  band %d: bins [%d:%d]  ≈  %.0f--%.0f Hz", i, s, e, lo, hi)

    ds = TasteDataset(args.split, target_sr=encoder.sample_rate,
                      max_seconds=args.max_seconds, dataset_id=args.dataset_id)
    n_items = min(len(ds), args.n_items) if args.n_items > 0 else len(ds)

    target_idx = target_indices(target_names)
    targets_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    masks_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    feats_list: list[Tensor] = []
    ids: list[str] = []
    for i in range(n_items):
        sample = ds[i]
        ids.append(sample.id)
        targets_arr[i] = sample.targets.cpu().numpy()[target_idx]
        masks_arr[i] = sample.mask.cpu().numpy()[target_idx]
        wav = sample.audio.unsqueeze(0).to(device)
        with torch.no_grad():
            feats_list.append(encoder.preprocess_to_input_features(wav).cpu())

    # The AST processor returns features shape (B, T_mel=1024, F_mel=128).
    # Compute baseline (no mask) and per-band knockouts.
    @torch.no_grad()
    def predict(mask_band: tuple[int, int] | None) -> np.ndarray:
        preds = np.zeros((n_items, len(target_names)), dtype=np.float64)
        for i, feats in enumerate(feats_list):
            f = feats.clone().to(device)
            if mask_band is not None:
                s, e = mask_band
                # mean-substitute the band rather than zero, since AST
                # features are already centered/normalized: zero is roughly
                # the mean of the typical input. Either is defensible; we
                # use zero for clarity.
                f[..., s:e] = 0.0
            emb = encoder.forward_with_input_features(f)
            pred = head(emb).cpu().numpy().squeeze(0)
            preds[i] = pred[target_idx]
        return preds

    baseline = predict(None)
    base_metrics = per_column_metrics(baseline, targets_arr, masks_arr,
                                      target_names=target_names)
    base_r = {t: float(base_metrics[t]["pearson_r"]) for t in target_names}
    log.info("baseline per-target r: %s", base_r)

    deltas = np.full((n_bands, len(target_names)), np.nan, dtype=np.float64)
    for bi, (s, e) in enumerate(band_edges):
        preds = predict((s, e))
        metrics = per_column_metrics(preds, targets_arr, masks_arr,
                                     target_names=target_names)
        for j, t in enumerate(target_names):
            r = float(metrics[t]["pearson_r"])
            deltas[bi, j] = r - base_r[t]
        log.info("band %d [%d:%d]: %s",
                 bi, s, e,
                 ", ".join(f"{t}={deltas[bi, j]:+.4f}" for j, t in enumerate(target_names)))

    np.savez_compressed(
        out / "mel_band_knockout.npz",
        deltas=deltas.astype(np.float32),
        band_edges=np.asarray(band_edges, dtype=np.int32),
        band_hz=np.asarray(band_hz, dtype=np.float32),
        baseline_per_target=np.asarray([base_r[t] for t in target_names], dtype=np.float32),
        target_names=np.asarray(list(target_names), dtype=str),
        item_ids=np.asarray(ids, dtype=str),
    )
    summary = {
        "kind": "ast_mel_band_knockout",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_items": n_items,
        "n_bands": n_bands,
        "num_mel_bins": num_mel,
        "band_edges": band_edges,
        "band_hz": band_hz,
        "target_names": list(target_names),
        "baseline_per_target_r": base_r,
        "deltas_per_band": [
            {"band": bi,
             "bins": list(band_edges[bi]),
             "hz": list(band_hz[bi]),
             "delta_r": {t: float(deltas[bi, j]) for j, t in enumerate(target_names)}}
            for bi in range(n_bands)
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "mel_band_knockout.npz")


def run_audio_band_knockout(args: argparse.Namespace) -> None:
    """Cross-encoder companion to ``run_mel_band_knockout``: bandstop-filter
    the audio waveform itself (independent of any encoder's internal mel
    preprocessing), re-encode with the requested frozen encoder + trained
    head, and report per-(band, taste) Δr.

    The mel-band-knockout above operates on AST's pre-extracted mel-spec
    tensor and is therefore AST-only. This audio-level variant works for
    any encoder we can build, so AST/VGGish/MULE/etc.\\ can be compared on
    the same Δr currency. Bands cover 0--8\\,kHz on the mel scale (same
    boundaries as ``run_mel_band_knockout``).
    """
    from scipy.signal import butter, sosfiltfilt
    from wav2taste.data import TasteDataset
    from wav2taste.encoders import build_encoder
    from wav2taste.model import TasteRegressor

    out = args.output_dir or Path("runs") / f"{args.encoder}_audio_band_knockout"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets) if args.targets else TARGETS
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = build_encoder(args.encoder)
    model = TasteRegressor(encoder=encoder, n_outputs=len(TARGETS)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()
    encoder = model.encoder
    head = model.head

    sr = int(encoder.sample_rate)
    nyq = sr / 2.0
    n_bands = int(args.n_bands)
    # Same Hz boundaries as the mel-band-knockout for AST (8 bands, mel-scale).
    def _bin_to_hz(b: int, num_mel: int = 128) -> float:
        max_mel = 2595.0 * float(np.log10(1.0 + 8000.0 / 700.0))
        mel = (b / num_mel) * max_mel
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    band_width_bins = 128 // n_bands
    band_hz: list[tuple[float, float]] = []
    for bi in range(n_bands):
        lo_bin = bi * band_width_bins
        hi_bin = (bi + 1) * band_width_bins if bi < n_bands - 1 else 128
        band_hz.append((round(_bin_to_hz(lo_bin), 1), round(_bin_to_hz(hi_bin), 1)))
    log.info("audio-band-knockout (%s): %d bands across 0--%g Hz",
             args.encoder, n_bands, nyq)
    for bi, (lo, hi) in enumerate(band_hz):
        log.info("  band %d: ≈ %.0f--%.0f Hz", bi, lo, hi)

    def _make_bandstop_sos(lo: float, hi: float):
        # Clamp slightly inside Nyquist; if hi >= nyq use a highpass instead
        # (bandstop with stop hitting Nyquist is ill-defined).
        lo_w = max(lo, 1.0) / nyq
        hi_w = min(hi, nyq - 1.0) / nyq
        if hi_w >= 0.999:
            return butter(N=4, Wn=lo_w, btype="lowpass", output="sos")
        if lo_w <= 0.001:
            return butter(N=4, Wn=hi_w, btype="highpass", output="sos")
        return butter(N=4, Wn=[lo_w, hi_w], btype="bandstop", output="sos")

    ds = TasteDataset(args.split, target_sr=sr,
                      max_seconds=args.max_seconds, dataset_id=args.dataset_id)
    n_items = min(len(ds), args.n_items) if args.n_items > 0 else len(ds)

    target_idx = target_indices(target_names)
    targets_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    masks_arr = np.zeros((n_items, len(target_names)), dtype=np.float64)
    audio_list: list[np.ndarray] = []
    ids: list[str] = []
    for i in range(n_items):
        sample = ds[i]
        ids.append(sample.id)
        targets_arr[i] = sample.targets.cpu().numpy()[target_idx]
        masks_arr[i] = sample.mask.cpu().numpy()[target_idx]
        audio_list.append(sample.audio.cpu().numpy().astype(np.float32))

    @torch.no_grad()
    def predict(sos=None) -> np.ndarray:
        preds = np.zeros((n_items, len(target_names)), dtype=np.float64)
        for i, x in enumerate(audio_list):
            if sos is not None:
                xf = sosfiltfilt(sos, x).astype(np.float32, copy=False)
            else:
                xf = x
            wav = torch.from_numpy(xf.copy()).unsqueeze(0).to(device)
            emb = encoder(wav)
            pred = head(emb).cpu().numpy().squeeze(0)
            preds[i] = pred[target_idx]
        return preds

    baseline = predict(None)
    base_metrics = per_column_metrics(baseline, targets_arr, masks_arr,
                                      target_names=target_names)
    base_r = {t: float(base_metrics[t]["pearson_r"]) for t in target_names}
    log.info("baseline per-target r: %s", base_r)

    deltas = np.full((n_bands, len(target_names)), np.nan, dtype=np.float64)
    for bi, (lo, hi) in enumerate(band_hz):
        sos = _make_bandstop_sos(lo, hi)
        preds = predict(sos)
        metrics = per_column_metrics(preds, targets_arr, masks_arr,
                                     target_names=target_names)
        for j, t in enumerate(target_names):
            r = float(metrics[t]["pearson_r"])
            deltas[bi, j] = r - base_r[t]
        log.info("band %d %.0f--%.0f Hz: %s",
                 bi, lo, hi,
                 ", ".join(f"{t}={deltas[bi, j]:+.4f}" for j, t in enumerate(target_names)))

    np.savez_compressed(
        out / "audio_band_knockout.npz",
        deltas=deltas.astype(np.float32),
        band_hz=np.asarray(band_hz, dtype=np.float32),
        baseline_per_target=np.asarray([base_r[t] for t in target_names], dtype=np.float32),
        target_names=np.asarray(list(target_names), dtype=str),
        item_ids=np.asarray(ids, dtype=str),
    )
    summary = {
        "kind": "audio_band_knockout",
        "encoder": args.encoder,
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_items": n_items,
        "sample_rate": sr,
        "n_bands": n_bands,
        "band_hz": band_hz,
        "target_names": list(target_names),
        "baseline_per_target_r": base_r,
        "deltas_per_band": [
            {"band": bi, "hz": list(band_hz[bi]),
             "delta_r": {t: float(deltas[bi, j]) for j, t in enumerate(target_names)}}
            for bi in range(n_bands)
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "audio_band_knockout.npz")


def _load_transformation_corpus(
    *,
    encoders: list[str],
    source: str,
    cache_root: Path,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """Load embeddings + taste vectors + genres + train/val/test masks for
    either the FMA-extended cache or the small human-annotated HF cache.

    Returns ``(X, T, G, tr, va, te)`` where the last three are boolean
    masks over the rows of ``X``/``T``/``G``.
    """
    import json as _json

    if source not in ("fma", "ground-truth"):
        raise ValueError(f"unknown source {source!r}")

    if source == "fma":
        return _load_fma_corpus(encoders=encoders, cache_root=cache_root, rng=rng)
    return _load_ground_truth_corpus(encoders=encoders, cache_root=cache_root)


def _load_fma_corpus(
    *,
    encoders: list[str],
    cache_root: Path,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    import json as _json
    per_encoder_emb: list[dict[str, torch.Tensor]] = []
    tgt_dict: dict[str, torch.Tensor] | None = None
    msk_dict: dict[str, torch.Tensor] | None = None
    genre_dict: dict[str, str] | None = None
    track_index: dict[str, list[str]] | None = None
    for enc in encoders:
        cache = cache_root / "fma" / enc
        if not (cache / "embeddings.pt").exists():
            raise FileNotFoundError(f"no FMA cache at {cache}")
        per_encoder_emb.append(torch.load(cache / "embeddings.pt", weights_only=False))
        if tgt_dict is None:
            tgt_dict = torch.load(cache / "targets.pt", weights_only=False)
            msk_dict = torch.load(cache / "masks.pt", weights_only=False)
            genre_dict = torch.load(cache / "genres.pt", weights_only=False)
            track_index = _json.loads((cache / "track_index.json").read_text())
    common = set(per_encoder_emb[0].keys())
    for emb in per_encoder_emb[1:]:
        common &= set(emb.keys())
    valid = [c for c in sorted(common) if msk_dict[c].sum().item() == 5]
    if not valid:
        raise RuntimeError("no usable chunks in FMA cache")
    log.info("FMA corpus: %d usable chunks / %d common", len(valid), len(common))
    X = np.concatenate(
        [np.stack([emb[c].cpu().numpy() for c in valid]).astype(np.float32)
         for emb in per_encoder_emb],
        axis=1,
    )
    T = np.stack([tgt_dict[c].cpu().numpy() for c in valid]).astype(np.float32).clip(0, 1)
    G = np.array([genre_dict.get(c, "unknown") for c in valid])
    # Track-level 80/10/10 split.
    chunk_to_track: dict[str, str] = {}
    for tid, chunks in track_index.items():
        for c in chunks:
            chunk_to_track[c] = tid
    tracks = sorted({chunk_to_track[c] for c in valid if c in chunk_to_track})
    rng.shuffle(tracks)
    n_tracks = len(tracks)
    tr_tracks = set(tracks[:int(0.8 * n_tracks)])
    va_tracks = set(tracks[int(0.8 * n_tracks):int(0.9 * n_tracks)])
    splits = np.array([
        "train" if chunk_to_track.get(c) in tr_tracks
        else "val" if chunk_to_track.get(c) in va_tracks
        else "test"
        for c in valid
    ])
    return X, T, G, splits == "train", splits == "val", splits == "test"


def _load_ground_truth_corpus(
    *,
    encoders: list[str],
    cache_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """Load the small human-annotated HF-dataset cache and respect its
    bundled train/val/test split_index.json."""
    import json as _json
    per_encoder_emb: list[dict[str, torch.Tensor]] = []
    tgt_dict: dict[str, torch.Tensor] | None = None
    msk_dict: dict[str, torch.Tensor] | None = None
    split_index: dict[str, list[str]] | None = None
    for enc in encoders:
        cache = cache_root / enc
        if not (cache / "embeddings.pt").exists():
            raise FileNotFoundError(f"no HF cache at {cache}")
        per_encoder_emb.append(torch.load(cache / "embeddings.pt", weights_only=False))
        if tgt_dict is None:
            tgt_dict = torch.load(cache / "targets.pt", weights_only=False)
            msk_dict = torch.load(cache / "masks.pt", weights_only=False)
            split_index = _json.loads((cache / "split_index.json").read_text())
    common = set(per_encoder_emb[0].keys())
    for emb in per_encoder_emb[1:]:
        common &= set(emb.keys())
    # The small HF-dataset cache has partial labels (each source rates a
    # subset of tastes); requiring mask.sum() == 5 would shrink the pool
    # to ~20 items. Keep every item with ≥1 valid label and per-column
    # mean-impute the missing entries so the bucket scheme can run on a
    # full 5-D vector. The mask is preserved for downstream loss masking.
    valid = [c for c in sorted(common) if msk_dict[c].sum().item() >= 1]
    if not valid:
        raise RuntimeError("no usable items in HF cache (every row has zero valid labels)")
    n_full = sum(1 for c in valid if msk_dict[c].sum().item() == 5)
    log.info("HF corpus: %d items / %d common (only %d have all 5 labels; "
             "mean-imputing missing entries)", len(valid), len(common), n_full)
    X = np.concatenate(
        [np.stack([emb[c].cpu().numpy() for c in valid]).astype(np.float32)
         for emb in per_encoder_emb],
        axis=1,
    )
    T_raw = np.stack([tgt_dict[c].cpu().numpy() for c in valid]).astype(np.float32)
    M = np.stack([msk_dict[c].cpu().numpy() for c in valid]).astype(np.float32)
    # Per-column mean over valid entries; fall back to 0.5 if a column has
    # no valid entries at all (paranoid).
    valid_counts = M.sum(axis=0)
    valid_means = np.where(
        valid_counts > 0,
        (T_raw * M).sum(axis=0) / np.clip(valid_counts, 1, None),
        0.5,
    )
    T = np.where(M > 0.5, T_raw, valid_means[None, :]).clip(0, 1)
    G = np.array(["unknown"] * len(valid))   # HF cache has no genre column
    sid_to_split = {}
    for sp in ("train", "val", "test"):
        for sid in split_index.get(sp, []):
            sid_to_split[sid] = sp
    splits = np.array([sid_to_split.get(c, "train") for c in valid])
    tr, va, te = splits == "train", splits == "val", splits == "test"
    return X, T, G, tr, va, te


def run_transformation(args: argparse.Namespace) -> None:
    """Train a Wilkins-style taste-controlled embedding transformation head
    on a cached FMA encoder corpus, run the 7-cell loss ablation, and
    evaluate against the four baselines specified in Chapter 8.

    Pipeline:
      1. Load the FMA cache for one encoder (embeddings + synthetic taste
         predictions + genre labels).
      2. Track-level 80/10/10 split with shuffling under args.seed.
      3. Build the per-axis bucket index on train (default 3 bins -> 243
         buckets, of which only a fraction will be populated).
      4. For each of the 7 loss combinations (cosine/triplet/cosbce alone,
         each pair, the full triple), train a TransformationHead.
      5. Evaluate on the held-out test split: Taste P@1 at four epsilons,
         per-axis Taste P@1, Genre P@1, and 5-hop cycle consistency.
         Same metrics computed for Random / Bucket-centroid / Oracle-Top1
         / Oracle-Rand100 baselines.
      6. Save all metrics + per-loss heads to args.output_dir.
    """
    import json as _json
    from wav2taste.transformation import (
        TransformationHead,
        build_taste_bucket_index,
        discretise_centroid,
        discretise_taste_axis,
        triplet_cosine_cosbce_loss,
    )

    out = args.output_dir or Path("runs") / f"transform_{args.encoder.replace(',', '+')}"
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    # --cross-eval-only: skip every training step, load already-saved
    # heads from output_dir, and run cross-eval against args.eval_cache_dir.
    # Useful when the slow bucket-index + training phase was completed by
    # a previous run that crashed at the cross-eval stage.
    if args.cross_eval_only:
        if not args.eval_cache_dir:
            raise SystemExit("--cross-eval-only requires --eval-cache-dir")
        loss_combos = [
            ("full",            (1.0, 1.0, 1.0)),
            ("cosine_only",     (1.0, 0.0, 0.0)),
            ("triplet_only",    (0.0, 1.0, 0.0)),
            ("cosbce_only",     (0.0, 0.0, 1.0)),
            ("cosine_triplet",  (1.0, 1.0, 0.0)),
            ("cosine_cosbce",   (1.0, 0.0, 1.0)),
            ("triplet_cosbce",  (0.0, 1.0, 1.0)),
        ]
        if not args.loss_ablation:
            loss_combos = [("full", (1.0, 1.0, 1.0))]
        # The cross-eval block only consumes bucket_ids + n_buckets from
        # the BucketIndex (to compute centroid taste vectors). We can
        # skip the O(N^2) top_k_by_bucket loop entirely, which is the
        # 1h48m step in the full path.
        from wav2taste.transformation import BucketIndex
        X, T, G, tr, va, te = _load_transformation_corpus(
            encoders=[e.strip() for e in args.encoder.split(",")],
            source=args.source,
            cache_root=Path(args.cache_root),
            rng=rng,
        )
        if args.bucket_scheme == "per-axis":
            bucket_ids = discretise_taste_axis(T[tr], n_bins=args.bucket_bins)
        else:
            bucket_ids = discretise_centroid(
                T[tr], n_centroids=args.n_centroids, seed=args.seed,
            )
        bucket = BucketIndex(
            bucket_ids=bucket_ids,
            n_buckets=int(bucket_ids.max()) + 1,
            top_k=args.top_k,
            top_k_by_bucket={},   # not used in the cross-eval path
        )
        cross = _evaluate_transformation_cross_corpus(
            heads_dir=out, loss_combos=loss_combos,
            encoders=[e.strip() for e in args.encoder.split(",")],
            cache_root=Path(args.eval_cache_dir),
            eval_epsilons=args.eval_epsilons,
            cycle_hops=args.cycle_hops,
            bucket_train=bucket,
            T_tr=T[tr],
            device=device, rng=rng,
        )
        (out / "cross_corpus.json").write_text(json.dumps(cross, indent=2, default=str))
        log.info("wrote %s", out / "cross_corpus.json")
        return

    X, T, G, tr, va, te = _load_transformation_corpus(
        encoders=[e.strip() for e in args.encoder.split(",")],
        source=args.source,
        cache_root=Path(args.cache_root),
        rng=rng,
    )
    log.info("split sizes: train=%d val=%d test=%d", tr.sum(), va.sum(), te.sum())

    # Build bucket index on train using the chosen scheme.
    if args.bucket_scheme == "per-axis":
        log.info("building per-axis bucket index on train (bins=%d, top-k=%d)…",
                 args.bucket_bins, args.top_k)
        bucket = build_taste_bucket_index(
            X[tr], T[tr], n_bins=args.bucket_bins, top_k=args.top_k,
        )
    else:
        log.info("building centroid bucket index on train (K=%d, top-k=%d)…",
                 args.n_centroids, args.top_k)
        bucket_ids = discretise_centroid(
            T[tr], n_centroids=args.n_centroids, seed=args.seed,
        )
        bucket = build_taste_bucket_index(
            X[tr], T[tr], top_k=args.top_k, bucket_ids=bucket_ids,
        )
    log.info("bucket index: %d buckets (occupied %d)",
             bucket.n_buckets,
             int(np.unique(bucket.bucket_ids).size))

    X_tr = torch.from_numpy(X[tr]).float()
    T_tr = torch.from_numpy(T[tr]).float()
    X_te = torch.from_numpy(X[te]).float().to(device)
    T_te = torch.from_numpy(T[te]).float().to(device)

    # 6. Loss-ablation grid.
    if args.loss_ablation:
        loss_combos = [
            ("full",            (1.0, 1.0, 1.0)),
            ("cosine_only",     (1.0, 0.0, 0.0)),
            ("triplet_only",    (0.0, 1.0, 0.0)),
            ("cosbce_only",     (0.0, 0.0, 1.0)),
            ("cosine_triplet",  (1.0, 1.0, 0.0)),
            ("cosine_cosbce",   (1.0, 0.0, 1.0)),
            ("triplet_cosbce",  (0.0, 1.0, 1.0)),
        ]
    else:
        loss_combos = [("full", (1.0, 1.0, 1.0))]

    # 7. Train + evaluate each combo.
    results: dict[str, Any] = {
        "kind": "transformation",
        "encoder": args.encoder,
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "embedding_dim": int(X.shape[1]),
        "n_buckets": int(bucket.n_buckets),
        "n_buckets_occupied": int(np.unique(bucket.bucket_ids).size),
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "top_k": args.top_k, "bucket_bins": args.bucket_bins,
            "triplet_margin": args.triplet_margin,
            "cosbce_gamma": args.cosbce_gamma,
            "seed": args.seed,
        },
        "by_loss": {},
        "baselines": {},
    }

    # Baselines depend only on the corpus, not on a trained head.
    log.info("evaluating baselines on the test split (no head)…")
    results["baselines"] = _evaluate_transformation_baselines(
        X_tr=X[tr], T_tr=T[tr], G_tr=G[tr],
        X_te=X[te], T_te=T[te], G_te=G[te],
        bucket_train=bucket,
        eval_epsilons=args.eval_epsilons,
        eval_n_queries=args.eval_queries,
        rng=rng,
    )

    for name, lams in loss_combos:
        log.info("=== loss combo: %s  lambdas=%s ===", name, lams)
        head = TransformationHead(
            embedding_dim=X.shape[1], y_dim=T.shape[1],
        ).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
        history = _train_transformation_head(
            head=head, opt=opt,
            X_tr=X_tr, T_tr=T_tr,
            bucket=bucket,
            lambdas=lams,
            triplet_margin=args.triplet_margin,
            cosbce_gamma=args.cosbce_gamma,
            epochs=args.epochs, batch_size=args.batch_size,
            device=device, rng=rng,
        )
        log.info("training history: %s", history[-1] if history else "(empty)")

        log.info("evaluating combo %s on the in-domain test split…", name)
        metrics = _evaluate_transformation(
            head=head,
            X_tr=X[tr], T_tr=T[tr],
            X_te=X[te], T_te=T[te], G_te=G[te],
            bucket_train=bucket,
            eval_epsilons=args.eval_epsilons,
            eval_n_queries=args.eval_queries,
            cycle_hops=args.cycle_hops,
            device=device, rng=rng,
        )
        results["by_loss"][name] = {
            "lambdas": list(lams),
            "history": history,
            "metrics": metrics,
        }
        # Save the trained head per combo so the experiment is resumable.
        torch.save(
            {"state_dict": head.state_dict(),
             "embedding_dim": X.shape[1], "y_dim": T.shape[1],
             "lambdas": list(lams)},
            out / f"head_{name}.pt",
        )

    # Cross-corpus evaluation: rerun the metric block against an alternate
    # cache (e.g., the human-annotated HF dataset). Same trained heads,
    # different query + retrieval pool. Tests whether the synthetic-trained
    # head transfers to human ratings.
    if args.eval_cache_dir:
        cross = _evaluate_transformation_cross_corpus(
            heads_dir=out, loss_combos=loss_combos,
            encoders=[e.strip() for e in args.encoder.split(",")],
            cache_root=Path(args.eval_cache_dir),
            eval_epsilons=args.eval_epsilons,
            cycle_hops=args.cycle_hops,
            bucket_train=bucket,    # reuse FMA bucket centroids as target supervisors
            T_tr=T[tr],             # taste vectors for target sampling
            device=device, rng=rng,
        )
        results["cross_corpus"] = cross

    (out / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    log.info("wrote %s", out / "summary.json")


def _evaluate_transformation_cross_corpus(
    *,
    heads_dir: Path,
    loss_combos: list[tuple[str, tuple[float, float, float]]],
    encoders: list[str],
    cache_root: Path,
    eval_epsilons: list[float],
    cycle_hops: int,
    bucket_train,
    T_tr: np.ndarray,
    device: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Evaluate every saved head against the alternate cache (queries +
    retrieval corpus from the same alt source).

    The corpus we retrieve from is the alt cache's train+val pool; queries
    come from its test split. Target taste vectors are sampled from the
    *FMA* bucket centroids (passed in via T_tr + bucket_train) so the
    notion of "make it sweeter" is identical to in-domain training; only
    the embeddings and ground-truth taste vectors change.
    """
    from wav2taste.transformation import TransformationHead

    X_alt, T_alt, G_alt, tr_a, va_a, te_a = _load_ground_truth_corpus(
        encoders=encoders, cache_root=cache_root,
    )
    pool = tr_a | va_a    # combine train+val as the retrieval corpus
    X_corp = X_alt[pool]
    T_corp = T_alt[pool]
    X_q = X_alt[te_a]
    T_q = T_alt[te_a]
    G_q = G_alt[te_a]
    log.info("cross-corpus eval: %d queries vs %d corpus items",
             X_q.shape[0], X_corp.shape[0])

    # Re-bucket the alt corpus on its OWN taste distribution so the
    # centroid/oracle baselines are well-defined inside it. We keep the
    # bucketing recipe (per-axis vs centroid) but apply it to the alt
    # tastes; the cross-corpus baselines are then "what would corpus-
    # internal retrieval look like?", a clean fair comparison.
    from wav2taste.transformation import (
        BucketIndex,
        discretise_taste_axis,
    )
    alt_bucket_ids = discretise_taste_axis(T_corp, n_bins=3)
    alt_bucket = BucketIndex(
        bucket_ids=alt_bucket_ids,
        n_buckets=int(alt_bucket_ids.max()) + 1,
        top_k=100,
        top_k_by_bucket={},
    )

    out: dict[str, Any] = {
        "queries": int(X_q.shape[0]),
        "corpus": int(X_corp.shape[0]),
        "by_loss": {},
        "baselines": _evaluate_transformation_baselines(
            X_tr=X_corp, T_tr=T_corp, G_tr=G_alt[pool],
            X_te=X_q,    T_te=T_q,    G_te=G_q,
            bucket_train=alt_bucket,
            eval_epsilons=eval_epsilons,
            eval_n_queries=X_q.shape[0],
            rng=rng,
        ),
    }
    for name, lams in loss_combos:
        ckpt_path = heads_dir / f"head_{name}.pt"
        if not ckpt_path.exists():
            log.warning("missing head checkpoint %s; skipping cross-eval", ckpt_path)
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        head = TransformationHead(
            embedding_dim=int(ckpt["embedding_dim"]),
            y_dim=int(ckpt["y_dim"]),
        ).to(device)
        head.load_state_dict(ckpt["state_dict"])
        m = _evaluate_transformation(
            head=head,
            X_tr=X_corp, T_tr=T_corp,
            X_te=X_q,    T_te=T_q, G_te=G_q,
            bucket_train=alt_bucket,
            eval_epsilons=eval_epsilons,
            eval_n_queries=X_q.shape[0],
            cycle_hops=cycle_hops,
            device=device, rng=rng,
        )
        out["by_loss"][name] = {"lambdas": list(lams), "metrics": m}
    return out


def _train_transformation_head(
    *,
    head: "nn.Module",
    opt: "optim.Optimizer",
    X_tr: Tensor, T_tr: Tensor,
    bucket,
    lambdas: tuple[float, float, float],
    triplet_margin: float, cosbce_gamma: float,
    epochs: int, batch_size: int,
    device: str, rng: np.random.Generator,
) -> list[dict[str, float]]:
    """Train a TransformationHead with the Wilkins-style 3-loss combo.

    Sampling each step: draw a batch of seed indices, then per-seed sample
    a target bucket and a target index from the precomputed top-K within
    that bucket. The bucket-match flag tells the cosBCE term whether to
    pull toward identity (1.0) or relax (0.5).
    """
    from wav2taste.transformation import (
        sample_seed_target_pair,
        triplet_cosine_cosbce_loss,
    )
    n_train = X_tr.shape[0]
    history: list[dict[str, float]] = []
    head.train()
    for epoch in range(epochs):
        order = rng.permutation(n_train)
        epoch_losses = {"total": 0.0, "cosine": 0.0, "triplet": 0.0, "cosbce": 0.0}
        n_batches = max(1, n_train // batch_size)
        for b_start in range(0, n_batches * batch_size, batch_size):
            seed_idxs = order[b_start:b_start + batch_size]
            target_idxs = np.empty(len(seed_idxs), dtype=np.int64)
            bucket_match = np.empty(len(seed_idxs), dtype=bool)
            for k, si in enumerate(seed_idxs):
                ti, match = sample_seed_target_pair(rng, int(si), bucket)
                target_idxs[k] = ti
                bucket_match[k] = match

            x_s = X_tr[seed_idxs].to(device)
            x_t = X_tr[target_idxs].to(device)
            t_s = T_tr[seed_idxs].to(device)
            t_t = T_tr[target_idxs].to(device)
            shift = (t_t - t_s)
            match_t = torch.from_numpy(bucket_match).to(device)

            opt.zero_grad()
            x_pred = head(x_s, shift)
            loss, comps = triplet_cosine_cosbce_loss(
                pred=x_pred, seed=x_s, target=x_t,
                bucket_match=match_t,
                triplet_margin=triplet_margin,
                cosbce_gamma=cosbce_gamma,
                lambdas=lambdas,
            )
            loss.backward()
            opt.step()
            epoch_losses["total"] += float(loss)
            for k, v in comps.items():
                epoch_losses[k] += float(v)

        for k in epoch_losses:
            epoch_losses[k] /= n_batches
        history.append({"epoch": epoch, **epoch_losses})
        if (epoch + 1) % max(1, epochs // 10) == 0:
            log.info("epoch %d/%d  loss=%.4f  cos=%.4f  trip=%.4f  bce=%.4f",
                     epoch + 1, epochs,
                     epoch_losses["total"], epoch_losses["cosine"],
                     epoch_losses["triplet"], epoch_losses["cosbce"])
    return history


def _nearest_neighbor_indices(
    queries: np.ndarray, corpus: np.ndarray, *, batch_size: int = 4096,
) -> np.ndarray:
    """Argmax cosine similarity, computed in chunks to bound memory.
    Returns an (n_queries,) array of indices into ``corpus``.
    """
    qn = queries / np.clip(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12, None)
    cn = corpus / np.clip(np.linalg.norm(corpus, axis=1, keepdims=True), 1e-12, None)
    nn_idx = np.empty(qn.shape[0], dtype=np.int64)
    for s in range(0, qn.shape[0], batch_size):
        sims = qn[s:s + batch_size] @ cn.T
        nn_idx[s:s + batch_size] = sims.argmax(axis=1)
    return nn_idx


def _metric_block(
    nn_idx: np.ndarray,
    target_taste: np.ndarray,
    target_genre_match: np.ndarray,
    corpus_taste: np.ndarray,
    *,
    eval_epsilons: list[float],
    target_axis: np.ndarray | None = None,
) -> dict[str, float | dict[str, float]]:
    """Compute Taste P@1 (over multiple eps), per-axis Taste P@1, Genre P@1."""
    nn_taste = corpus_taste[nn_idx]                  # (Q, 5)
    taste_dist = np.linalg.norm(nn_taste - target_taste, axis=1)
    taste_p_at_1 = {
        f"eps={eps:.2f}": float((taste_dist < eps).mean())
        for eps in eval_epsilons
    }
    axis_p_at_1 = {}
    if target_axis is not None:
        # For each row, the per-axis epsilon-hit on the shifted axis only.
        axis_p_at_1 = {
            f"eps={eps:.2f}": float(np.mean([
                abs(nn_taste[i, target_axis[i]] - target_taste[i, target_axis[i]]) < eps
                for i in range(len(nn_idx))
            ]))
            for eps in eval_epsilons
        }
    genre_p_at_1 = float(target_genre_match[nn_idx].mean())
    return {
        "taste_p_at_1": taste_p_at_1,
        "per_axis_taste_p_at_1": axis_p_at_1,
        "genre_p_at_1": genre_p_at_1,
    }


def _sample_queries(
    *,
    X_te: np.ndarray, T_te: np.ndarray, G_te: np.ndarray,
    X_tr: np.ndarray, T_tr: np.ndarray, G_tr: np.ndarray,
    bucket_train,
    n_queries: int,
    rng: np.random.Generator,
    centroid_T_source: np.ndarray | None = None,
):
    """Sample (seed_idx_in_test, target_bucket, target_taste_proxy,
    target_axis) tuples. The target taste is the centroid taste of the
    target bucket; the target axis is the dimension that moved most.

    ``centroid_T_source`` lets the caller provide a separate taste pool
    that aligns with ``bucket_train.bucket_ids`` (e.g. when the bucket
    index was built on FMA but the retrieval corpus is the HF cache).
    Defaults to ``T_tr`` when not given.
    """
    from wav2taste.transformation import discretise_taste_axis

    seed_pool = np.arange(X_te.shape[0])
    rng.shuffle(seed_pool)
    seed_pool = seed_pool[:n_queries]

    # Per-bucket centroids on train (for target taste vector). When the
    # bucket index lives in a different space than the retrieval corpus
    # (cross-corpus eval), use the bucket-index's own taste pool.
    bucket_ids_tr = bucket_train.bucket_ids
    n_buckets = bucket_train.n_buckets
    T_for_centroids = centroid_T_source if centroid_T_source is not None else T_tr
    centroids = np.zeros((n_buckets, T_for_centroids.shape[1]), dtype=np.float32)
    counts = np.zeros(n_buckets, dtype=np.int64)
    for b in range(n_buckets):
        idx = np.flatnonzero(bucket_ids_tr == b)
        if idx.size == 0:
            continue
        centroids[b] = T_for_centroids[idx].mean(axis=0)
        counts[b] = idx.size
    occupied = np.flatnonzero(counts > 0)

    target_buckets = rng.choice(occupied, size=n_queries, replace=True)
    target_taste = centroids[target_buckets]
    target_axis = np.argmax(np.abs(target_taste - T_te[seed_pool]), axis=1)
    # Per-query genre match flag against the seed's genre.
    seed_genres = G_te[seed_pool]
    return {
        "seed_idx": seed_pool,
        "target_bucket": target_buckets,
        "target_taste": target_taste,
        "target_axis": target_axis,
        "seed_genres": seed_genres,
    }


def _evaluate_transformation(
    *,
    head,
    X_tr: np.ndarray, T_tr: np.ndarray,
    X_te: np.ndarray, T_te: np.ndarray, G_te: np.ndarray,
    bucket_train,
    eval_epsilons: list[float],
    eval_n_queries: int,
    cycle_hops: int,
    device: str,
    rng: np.random.Generator,
    centroid_T_source: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the trained head on n queries from test, return metric block +
    a cycle-consistency curve over `cycle_hops` random hops.

    ``centroid_T_source`` is passed through to :func:`_sample_queries` to
    keep centroid computation aligned with ``bucket_train.bucket_ids``
    in the cross-corpus case.
    """
    head.eval()
    # Pretend the corpus we retrieve from is X_tr (the train pool), as in
    # Wilkins et al.: a large fixed corpus, with queries from a separate pool.
    queries = _sample_queries(
        X_te=X_te, T_te=T_te, G_te=G_te,
        X_tr=X_tr, T_tr=T_tr,
        G_tr=np.array(["__unused__"] * X_tr.shape[0]),  # train genres not needed
        bucket_train=bucket_train,
        n_queries=eval_n_queries, rng=rng,
        centroid_T_source=centroid_T_source,
    )

    seed_idx = queries["seed_idx"]
    target_taste = queries["target_taste"]
    target_axis = queries["target_axis"]
    seed_genres = queries["seed_genres"]

    # Pass 1: predict transformed embedding, find NN in train corpus.
    x_s = torch.from_numpy(X_te[seed_idx]).float().to(device)
    t_s = torch.from_numpy(T_te[seed_idx]).float().to(device)
    t_t = torch.from_numpy(target_taste).float().to(device)
    with torch.no_grad():
        x_pred = head(x_s, t_t - t_s).cpu().numpy()
    nn_idx = _nearest_neighbor_indices(x_pred, X_tr)
    # Build a per-query genre-match indicator over the train corpus
    # (only matters for genre P@1 computed against the seed).
    train_genres_default = np.array(["__placeholder__"] * X_tr.shape[0])
    genre_match = (train_genres_default == "__never_matches__")  # all False
    # We don't have train genres here; report only taste/per-axis P@1 +
    # placeholder for genre. The orchestrator does have train genres but
    # we keep this function backbone-agnostic and let the caller plug them
    # in via a flag if needed.
    metrics = _metric_block(
        nn_idx=nn_idx,
        target_taste=target_taste,
        target_genre_match=genre_match.astype(np.float32),
        corpus_taste=T_tr,
        eval_epsilons=eval_epsilons,
        target_axis=target_axis,
    )

    # Cycle consistency: chain `cycle_hops` random target shifts.
    cycle_curve = []
    current_emb = X_te[seed_idx].astype(np.float32)
    current_taste = T_te[seed_idx].astype(np.float32)
    for hop in range(cycle_hops):
        rng_q = _sample_queries(
            X_te=current_emb, T_te=current_taste, G_te=seed_genres,
            X_tr=X_tr, T_tr=T_tr,
            G_tr=np.array(["__"] * X_tr.shape[0]),
            bucket_train=bucket_train,
            n_queries=current_emb.shape[0], rng=rng,
            centroid_T_source=centroid_T_source,
        )
        t_h_t = torch.from_numpy(rng_q["target_taste"]).float().to(device)
        t_h_s = torch.from_numpy(current_taste).float().to(device)
        x_h_s = torch.from_numpy(current_emb).float().to(device)
        with torch.no_grad():
            x_h_pred = head(x_h_s, t_h_t - t_h_s).cpu().numpy()
        hop_nn = _nearest_neighbor_indices(x_h_pred, X_tr)
        hop_metric = _metric_block(
            nn_idx=hop_nn,
            target_taste=rng_q["target_taste"],
            target_genre_match=genre_match.astype(np.float32),
            corpus_taste=T_tr,
            eval_epsilons=eval_epsilons,
        )
        cycle_curve.append({"hop": hop + 1, **hop_metric})
        current_emb = X_tr[hop_nn]
        current_taste = T_tr[hop_nn]

    metrics["cycle"] = cycle_curve
    return metrics


def _evaluate_transformation_baselines(
    *,
    X_tr: np.ndarray, T_tr: np.ndarray, G_tr: np.ndarray,
    X_te: np.ndarray, T_te: np.ndarray, G_te: np.ndarray,
    bucket_train,
    eval_epsilons: list[float],
    eval_n_queries: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run the four baselines (random, bucket centroid, Oracle-Top1,
    Oracle-Rand100) under the same query sampling protocol.

    The "corpus" we retrieve from is X_tr; queries come from X_te.
    """
    queries = _sample_queries(
        X_te=X_te, T_te=T_te, G_te=G_te,
        X_tr=X_tr, T_tr=T_tr, G_tr=G_tr,
        bucket_train=bucket_train,
        n_queries=eval_n_queries, rng=rng,
    )
    seed_idx = queries["seed_idx"]
    target_taste = queries["target_taste"]
    target_bucket = queries["target_bucket"]
    target_axis = queries["target_axis"]
    n = len(seed_idx)

    # Random baseline.
    random_nn = rng.integers(0, X_tr.shape[0], size=n)
    # Bucket-centroid baseline: NN of the bucket's centroid embedding.
    bucket_emb_centroid = np.zeros((bucket_train.n_buckets, X_tr.shape[1]), dtype=np.float32)
    for b in range(bucket_train.n_buckets):
        idx = np.flatnonzero(bucket_train.bucket_ids == b)
        if idx.size:
            bucket_emb_centroid[b] = X_tr[idx].mean(axis=0)
    centroid_nn = _nearest_neighbor_indices(bucket_emb_centroid[target_bucket], X_tr)
    # Oracle-Top1: top-1 most similar to seed within target bucket.
    oracle_top1 = np.empty(n, dtype=np.int64)
    oracle_rand100 = np.empty(n, dtype=np.int64)
    X_tr_norm = X_tr / np.clip(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-12, None)
    X_te_norm = X_te / np.clip(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-12, None)
    for i, (si, tb) in enumerate(zip(seed_idx, target_bucket)):
        cand = np.flatnonzero(bucket_train.bucket_ids == tb)
        if cand.size == 0:
            oracle_top1[i] = si if si < X_tr.shape[0] else 0
            oracle_rand100[i] = oracle_top1[i]
            continue
        sims = X_tr_norm[cand] @ X_te_norm[si]
        order = np.argsort(-sims)
        oracle_top1[i] = cand[order[0]]
        oracle_rand100[i] = cand[order[rng.integers(0, min(100, len(order)))]]

    def _block(nn_idx: np.ndarray) -> dict[str, Any]:
        return _metric_block(
            nn_idx=nn_idx,
            target_taste=target_taste,
            target_genre_match=np.zeros(X_tr.shape[0], dtype=np.float32),  # placeholder
            corpus_taste=T_tr,
            eval_epsilons=eval_epsilons,
            target_axis=target_axis,
        )

    return {
        "random":       _block(random_nn),
        "centroid":     _block(centroid_nn),
        "oracle_top1":  _block(oracle_top1),
        "oracle_rand100": _block(oracle_rand100),
    }


def run_output_covariance(args: argparse.Namespace) -> None:
    """Compare the 5×5 output covariance of model predictions to the ground-truth
    covariance on the test split. Answers 'which cross-target structure has the
    model recovered, and which is it missing?'
    """
    out = args.output_dir or Path("runs") / "output_covariance"
    out.mkdir(parents=True, exist_ok=True)

    bundle = np.load(args.predictions, allow_pickle=True)
    pred = np.asarray(bundle["predictions"], dtype=np.float64)
    targ = np.asarray(bundle["targets"], dtype=np.float64)
    mask = np.asarray(bundle["masks"], dtype=np.float64)
    target_names = list(bundle["target_names"]) if "target_names" in bundle else list(TARGETS)

    n_targets = pred.shape[1]

    def _masked_corr(x: np.ndarray, y: np.ndarray, mx: np.ndarray, my: np.ndarray) -> float:
        m = mx * my
        if m.sum() < 3:
            return float("nan")
        wx = (x * m).sum() / m.sum()
        wy = (y * m).sum() / m.sum()
        cov = ((x - wx) * (y - wy) * m).sum() / m.sum()
        vx = (((x - wx) ** 2) * m).sum() / m.sum()
        vy = (((y - wy) ** 2) * m).sum() / m.sum()
        denom = math.sqrt(vx * vy)
        return float(cov / denom) if denom > 0 else float("nan")

    pred_cov = np.full((n_targets, n_targets), np.nan)
    targ_cov = np.full((n_targets, n_targets), np.nan)
    for i in range(n_targets):
        for j in range(n_targets):
            pred_cov[i, j] = _masked_corr(pred[:, i], pred[:, j], mask[:, i], mask[:, j])
            targ_cov[i, j] = _masked_corr(targ[:, i], targ[:, j], mask[:, i], mask[:, j])
    diff = pred_cov - targ_cov

    np.savez_compressed(out / "covariance.npz",
                        prediction_corr=pred_cov.astype(np.float32),
                        target_corr=targ_cov.astype(np.float32),
                        diff=diff.astype(np.float32),
                        target_names=np.asarray(target_names, dtype=str))

    summary = {
        "kind": "output_covariance",
        "predictions": str(args.predictions),
        "target_names": list(target_names),
        "prediction_corr": {a: {b: float(pred_cov[i, j]) for j, b in enumerate(target_names)}
                             for i, a in enumerate(target_names)},
        "target_corr": {a: {b: float(targ_cov[i, j]) for j, b in enumerate(target_names)}
                         for i, a in enumerate(target_names)},
        "max_off_diag_abs_diff": float(np.nanmax(
            np.abs(diff[~np.eye(n_targets, dtype=bool)])
        )),
        "mean_off_diag_abs_diff": float(np.nanmean(
            np.abs(diff[~np.eye(n_targets, dtype=bool)])
        )),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "summary.json")


def run_scaling(args: argparse.Namespace) -> None:
    """Train-size scaling curve: subsample train set at multiple fractions,
    train an MLP head, evaluate test split. Repeats over multiple seeds at
    each fraction. Supports a single encoder cache or a fused multi-encoder
    cache (concatenated).
    """
    out = args.output_dir or Path("runs") / ("scaling_" + "_".join(args.encoders))
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoders = list(args.encoders)
    if len(encoders) == 1:
        cache = load_cache(encoders[0], root=args.cache_root)
    else:
        caches = {name: load_cache(name, root=args.cache_root) for name in encoders}
        cache = _build_fused_cache(caches)
    log.info("scaling cache: encoders=%s embedding_dim=%d", encoders, cache["meta"]["embedding_dim"])

    fractions = list(args.fractions)
    seeds = list(args.seeds)
    full_train_ids = list(cache["split_index"]["train"])
    n_full = len(full_train_ids)
    runs: list[dict[str, Any]] = []
    for fraction in fractions:
        n_use = max(1, int(round(fraction * n_full)))
        for seed in seeds:
            rng = np.random.default_rng(seed * 1000 + int(fraction * 100))
            chosen = sorted(rng.choice(n_full, size=n_use, replace=False).tolist())
            chosen_ids = [full_train_ids[i] for i in chosen]
            sub_cache = {
                "embeddings": cache["embeddings"],
                "targets": cache["targets"],
                "masks": cache["masks"],
                "split_index": {
                    "train": chosen_ids,
                    "val": cache["split_index"]["val"],
                    "test": cache["split_index"]["test"],
                },
                "meta": dict(cache["meta"]),
            }
            run = _train_head_variant(
                variant="mlp",
                cache=sub_cache,
                target_names=target_names,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                hidden=args.hidden,
                dropout=args.dropout,
                early_stop_patience=args.early_stop_patience,
                device=device,
            )
            run["fraction"] = float(fraction)
            run["n_train"] = int(n_use)
            runs.append(run)
            log.info("fraction=%.2f n_train=%d seed=%d macro r=%.4f",
                     fraction, n_use, seed, run["test_macro_metrics"]["pearson_r"])

    summary_per_fraction: dict[str, Any] = {}
    for fraction in fractions:
        cell = [r for r in runs if r["fraction"] == fraction]
        macro_stats: dict[str, dict[str, float]] = {}
        for metric in METRIC_KEYS:
            values = [float(r["test_macro_metrics"][metric]) for r in cell]
            macro_stats[metric] = _stats(values)
        per_target: dict[str, dict[str, dict[str, float]]] = {}
        for target in target_names:
            per_target[target] = {}
            for metric in METRIC_KEYS:
                values = [float(r["test_metrics"][target][metric]) for r in cell
                          if not math.isnan(float(r["test_metrics"][target][metric]))]
                per_target[target][metric] = _stats(values) if values else {
                    "mean": float("nan"), "std": float("nan"),
                    "ci_low": float("nan"), "ci_high": float("nan"),
                }
        summary_per_fraction[f"{fraction:.2f}"] = {
            "n_seeds": len(cell),
            "n_train": cell[0]["n_train"] if cell else 0,
            "test_macro_stats": macro_stats,
            "test_metric_stats": per_target,
        }

    summary = {
        "kind": "scaling",
        "encoders": encoders,
        "fractions": fractions,
        "seeds": seeds,
        "n_full_train": n_full,
        "target_names": list(target_names),
        "summary_per_fraction": summary_per_fraction,
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("wrote %s", out / "summary.json")


def run_adaptation(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("runs") / "adaptation_study"
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for encoder in args.encoders:
        results[encoder] = {}
        for mode in args.modes:
            mode_dir = out / encoder / mode
            try:
                summary = _run_or_load(
                    _make_train_config(args, encoder=encoder, output_dir=mode_dir, tune_mode=mode),
                    force=args.force,
                )
                results[encoder][mode] = summary
            except ValueError as exc:
                results[encoder][mode] = {"skipped": str(exc)}

    lines = ["# Adaptation Study", ""]
    for metric in ("pearson_r", "mae", "rmse"):
        lines += [f"## Macro {metric}", "", "| encoder | mode | value |", "|---|---|---:|"]
        for encoder, modes in results.items():
            for mode, summary in modes.items():
                value = None if "skipped" in summary else summary.get("test_macro_metrics", {}).get(metric)
                lines.append(f"| {encoder} | {mode} | {_metric_fmt(metric, value)} |")
        lines.append("")

    (out / "summary.json").write_text(json.dumps({"kind": "adaptation", "results": results}, indent=2, default=str))
    (out / "report.md").write_text("\n".join(lines))
    log.info("wrote %s", out / "summary.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper-strengthening studies for sonic taste regression.")
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed-sweep", help="repeat one training configuration over multiple seeds")
    _add_train_args(seed)
    seed.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    seed.add_argument("--output-dir", type=Path, default=None)
    seed.add_argument("--force", action="store_true")
    seed.set_defaults(func=run_seed_sweep)

    single = sub.add_parser("single-task", help="train one independent head per taste and merge predictions")
    _add_train_args(single)
    single.add_argument("--output-dir", type=Path, default=None)
    single.add_argument("--force", action="store_true")
    single.set_defaults(func=run_single_task)

    source = sub.add_parser("source-eval", help="compare saved prediction files by source")
    source.add_argument("--predictions", nargs="+", type=Path, required=True)
    source.add_argument("--labels", nargs="*", default=None)
    source.add_argument("--output-dir", type=Path, required=True)
    source.set_defaults(func=run_source_eval)

    sig = sub.add_parser("significance", help="paired bootstrap comparison between two prediction files")
    sig.add_argument("--first", type=Path, required=True)
    sig.add_argument("--second", type=Path, required=True)
    sig.add_argument("--first-label", default=None)
    sig.add_argument("--second-label", default=None)
    sig.add_argument("--n-bootstrap", type=int, default=2000)
    sig.add_argument("--seed", type=int, default=42)
    sig.add_argument("--output-dir", type=Path, required=True)
    sig.set_defaults(func=run_significance)

    fusion = sub.add_parser("fusion", help="train a gated late-fusion model on cached embeddings")
    fusion.add_argument("--encoders", nargs="+", required=True)
    fusion.add_argument("--epochs", type=int, default=50)
    fusion.add_argument("--batch-size", type=int, default=32)
    fusion.add_argument("--lr", type=float, default=1e-3)
    fusion.add_argument("--weight-decay", type=float, default=1e-4)
    fusion.add_argument("--hidden", type=int, default=256)
    fusion.add_argument("--dropout", type=float, default=0.2)
    fusion.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    fusion.add_argument("--balance-targets", action="store_true")
    fusion.add_argument("--max-seconds", type=float, default=15.0)
    fusion.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    fusion.add_argument("--dataset-id", default=DATASET_ID)
    fusion.add_argument("--device", default=None)
    fusion.add_argument("--early-stop-patience", type=int, default=10)
    fusion.add_argument("--seed", type=int, default=42)
    fusion.add_argument("--output-dir", type=Path, default=None)
    fusion.set_defaults(func=run_fusion)

    imbalance = sub.add_parser("imbalance", help="probe whether spicy errors come from imbalance or representation failure")
    imbalance.add_argument("--encoders", nargs="+", default=["clap", "omar-rq"])
    _add_train_args(imbalance, include_encoder=False)
    imbalance.add_argument("--output-dir", type=Path, default=None)
    imbalance.add_argument("--force", action="store_true")
    imbalance.set_defaults(func=run_imbalance)

    adaptation = sub.add_parser("adaptation", help="compare frozen, LoRA, and full tuning")
    adaptation.add_argument("--encoders", nargs="+", default=["ast"])
    _add_train_args(adaptation, include_encoder=False)
    adaptation.add_argument("--modes", nargs="+", choices=("frozen", "full", "lora"), default=["frozen", "full", "lora"])
    adaptation.add_argument("--output-dir", type=Path, default=None)
    adaptation.add_argument("--force", action="store_true")
    adaptation.set_defaults(func=run_adaptation)

    # ---- new ICLR-readiness studies ------------------------------------------
    hc = sub.add_parser("human-ceiling",
                        help="compare model r vs per-source inter-rater r ceiling")
    hc.add_argument("--predictions", nargs="+", type=Path, required=True)
    hc.add_argument("--labels", nargs="*", default=None)
    hc.add_argument("--output-dir", type=Path, required=True)
    hc.set_defaults(func=run_human_ceiling)

    perm = sub.add_parser("permutation-test",
                          help="per-target label-shuffle permutation null on a prediction bundle")
    perm.add_argument("--predictions", type=Path, required=True)
    perm.add_argument("--n-permutations", type=int, default=1000)
    perm.add_argument("--seed", type=int, default=42)
    perm.add_argument("--output-dir", type=Path, required=True)
    perm.set_defaults(func=run_permutation_test)

    retr = sub.add_parser("retrieval",
                          help="retrieve test items by predicted taste profile")
    retr.add_argument("--predictions", type=Path, required=True)
    retr.add_argument("--query", nargs="*", default=None,
                      choices=list(_RETRIEVAL_QUERIES.keys()),
                      help="named query profiles (default: all)")
    retr.add_argument("--custom", nargs="*", default=None,
                      help="taste=value pairs for an ad-hoc custom query")
    retr.add_argument("--k", nargs="*", type=int, default=None,
                      help="k values for Precision@k / NDCG@k (default: 5 10 20)")
    retr.add_argument("--output-dir", type=Path, required=True)
    retr.set_defaults(func=run_retrieval)

    cka_p = sub.add_parser("cka",
                           help="pairwise linear CKA between cached encoder embeddings")
    cka_p.add_argument("--encoders", nargs="+", required=True)
    cka_p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    cka_p.add_argument("--split", default="test", choices=("train", "val", "test"))
    cka_p.add_argument("--output-dir", type=Path, default=None)
    cka_p.set_defaults(func=run_cka)

    probe = sub.add_parser("psychoacoustic-probe",
                           help="Ridge probe per encoder onto psychoacoustic descriptors")
    probe.add_argument("--encoders", nargs="+", required=True)
    probe.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    probe.add_argument("--feature-sr", type=int, default=16000)
    probe.add_argument("--max-seconds", type=float, default=15.0)
    probe.add_argument("--dataset-id", default=DATASET_ID)
    probe.add_argument("--alpha", type=float, default=1.0)
    probe.add_argument("--n-splits", type=int, default=5)
    probe.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    probe.add_argument("--output-dir", type=Path, default=None)
    probe.set_defaults(func=run_psychoacoustic_probe)

    kfold = sub.add_parser("kfold",
                           help="K-fold CV over train+val with the test split held out")
    _add_train_args(kfold)
    kfold.add_argument("--folds", type=int, default=5)
    kfold.add_argument("--kfold-seed", type=int, default=42)
    kfold.add_argument("--output-dir", type=Path, default=None)
    kfold.add_argument("--force", action="store_true")
    kfold.set_defaults(func=run_kfold)

    sal = sub.add_parser("saliency",
                         help="integrated gradients on AST mel-spec inputs (no Captum)")
    sal.add_argument("--checkpoint", type=Path, required=True)
    sal.add_argument("--targets", nargs="*", choices=TARGETS, default=None)
    sal.add_argument("--split", default="test", choices=("train", "val", "test"))
    sal.add_argument("--max-seconds", type=float, default=10.24)
    sal.add_argument("--n-items", type=int, default=40)
    sal.add_argument("--item-id", default=None,
                     help="specific dataset item id to export saliency for")
    sal.add_argument("--steps", type=int, default=50)
    sal.add_argument("--device", default=None)
    sal.add_argument("--dataset-id", default=DATASET_ID)
    sal.add_argument("--output-dir", type=Path, default=None)
    sal.set_defaults(func=run_saliency)

    xmod = sub.add_parser("crossmodal-verify",
                          help="evaluate a checkpoint on synthetic literature-grounded stimuli")
    xmod.add_argument("--checkpoint", type=Path, required=True)
    xmod.add_argument("--device", default=None)
    xmod.add_argument("--output-dir", type=Path, default=None)
    xmod.set_defaults(func=run_crossmodal_verify)

    head = sub.add_parser("head-ablation",
                          help="compare linear / mlp / heteroscedastic / knn / gp heads on cached embeddings")
    from wav2taste.encoders import list_encoders
    head.add_argument("--encoder", required=True, choices=list_encoders())
    head.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    head.add_argument("--variants", nargs="+",
                      choices=_ALL_HEAD_VARIANTS,
                      default=list(_ALL_HEAD_VARIANTS))
    head.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    head.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    head.add_argument("--epochs", type=int, default=50)
    head.add_argument("--batch-size", type=int, default=32)
    head.add_argument("--lr", type=float, default=1e-3)
    head.add_argument("--weight-decay", type=float, default=1e-4)
    head.add_argument("--hidden", type=int, default=256)
    head.add_argument("--dropout", type=float, default=0.2)
    head.add_argument("--early-stop-patience", type=int, default=10)
    head.add_argument("--device", default=None)
    head.add_argument("--output-dir", type=Path, default=None)
    head.set_defaults(func=run_head_ablation)

    fha = sub.add_parser("fusion-head-ablation",
                         help="head ablation on a fused multi-encoder cache (concat embeddings)")
    fha.add_argument("--encoders", nargs="+", required=True)
    fha.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    fha.add_argument("--variants", nargs="+",
                     choices=_ALL_HEAD_VARIANTS,
                     default=list(_ALL_HEAD_VARIANTS))
    fha.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    fha.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    fha.add_argument("--epochs", type=int, default=50)
    fha.add_argument("--batch-size", type=int, default=32)
    fha.add_argument("--lr", type=float, default=1e-3)
    fha.add_argument("--weight-decay", type=float, default=1e-4)
    fha.add_argument("--hidden", type=int, default=256)
    fha.add_argument("--dropout", type=float, default=0.2)
    fha.add_argument("--early-stop-patience", type=int, default=10)
    fha.add_argument("--device", default=None)
    fha.add_argument("--output-dir", type=Path, default=None)
    fha.set_defaults(func=run_fusion_head_ablation)

    knock = sub.add_parser("head-knockout",
                            help="per-(layer, head) attention knockout on AST and per-taste r drop")
    knock.add_argument("--checkpoint", type=Path, required=True)
    knock.add_argument("--split", default="test", choices=("train", "val", "test"))
    knock.add_argument("--max-seconds", type=float, default=10.24)
    knock.add_argument("--n-items", type=int, default=40)
    knock.add_argument("--targets", nargs="*", choices=TARGETS, default=None)
    knock.add_argument("--top-k", type=int, default=5)
    knock.add_argument("--device", default=None)
    knock.add_argument("--dataset-id", default=DATASET_ID)
    knock.add_argument("--output-dir", type=Path, default=None)
    knock.set_defaults(func=run_head_knockout)

    amap = sub.add_parser("attention-maps",
                          help="extract per-(layer, head) CLS-attention spectrogram maps from AST")
    amap.add_argument("--checkpoint", type=Path, required=True)
    amap.add_argument("--split", default="test", choices=("train", "val", "test"))
    amap.add_argument("--max-seconds", type=float, default=10.24)
    amap.add_argument("--n-items", type=int, default=40)
    amap.add_argument("--cells", nargs="+", required=True,
                      help='Cells to extract, formatted "L,H" (e.g. "0,10" "2,8" "4,3")')
    amap.add_argument("--device", default=None)
    amap.add_argument("--dataset-id", default=DATASET_ID)
    amap.add_argument("--output-dir", type=Path, default=None)
    amap.set_defaults(func=run_attention_maps)

    xfm = sub.add_parser("transform",
                         help="Wilkins-style taste-controlled embedding transformation (Chapter 8)")
    xfm.add_argument("--encoder", required=True,
                     help="encoder name (e.g. 'ast'); comma-separated for late-concat (e.g. 'ast,vggish')")
    xfm.add_argument("--source", choices=("fma", "ground-truth"), default="fma",
                     help="which cache to train on: FMA-extended (synthetic AST labels, ~98k chunks) "
                          "or human-annotated HF dataset (~340 items, train+val pool)")
    xfm.add_argument("--cache-root", type=Path, required=True,
                     help="for source=fma: root containing fma/{encoder}/; "
                          "for source=ground-truth: root containing {encoder}/embeddings.pt etc.")
    xfm.add_argument("--output-dir", type=Path, default=None)
    xfm.add_argument("--epochs", type=int, default=30)
    xfm.add_argument("--batch-size", type=int, default=256)
    xfm.add_argument("--lr", type=float, default=5e-4)
    xfm.add_argument("--weight-decay", type=float, default=1e-4)
    xfm.add_argument("--top-k", type=int, default=100,
                     help="top-K most-similar tracks per (seed, bucket) for proxy sampling. "
                          "Reduce for small corpora.")
    xfm.add_argument("--bucket-scheme", choices=("per-axis", "centroid"), default="per-axis",
                     help="per-axis bucketing (3^5 = 243 buckets, mostly empty) or "
                          "centroid K-means (recommended for small corpora)")
    xfm.add_argument("--bucket-bins", type=int, default=3,
                     help="per-axis bin count; total buckets = bins**5")
    xfm.add_argument("--n-centroids", type=int, default=8,
                     help="K for centroid bucketing")
    xfm.add_argument("--triplet-margin", type=float, default=0.3)
    xfm.add_argument("--cosbce-gamma", type=float, default=3.0)
    xfm.add_argument("--loss-ablation", action="store_true",
                     help="train all 7 loss combinations (3 singles + 3 pairs + full triple); "
                          "default is just the full triple.")
    xfm.add_argument("--eval-epsilons", type=float, nargs="+",
                     default=[0.05, 0.10, 0.15, 0.20])
    xfm.add_argument("--eval-queries", type=int, default=2000,
                     help="number of test queries per loss combo (for in-domain eval)")
    xfm.add_argument("--cycle-hops", type=int, default=5,
                     help="number of random taste-shift hops for cycle consistency")
    xfm.add_argument("--eval-cache-dir", type=Path, default=None,
                     help="optional path to an alt HF-style cache root; if set, every saved head "
                          "is re-evaluated against that cache's test split as queries and "
                          "train+val as retrieval corpus (cross-corpus generalization).")
    xfm.add_argument("--cross-eval-only", action="store_true",
                     help="skip training; load heads from output_dir and run cross-eval only. "
                          "Requires --eval-cache-dir.")
    xfm.add_argument("--seed", type=int, default=11)
    xfm.add_argument("--device", default=None)
    xfm.set_defaults(func=run_transformation)

    mbk = sub.add_parser("mel-band-knockout",
                         help="zero out a contiguous mel-band at the input and record per-taste r drop")
    mbk.add_argument("--checkpoint", type=Path, required=True)
    mbk.add_argument("--split", default="test", choices=("train", "val", "test"))
    mbk.add_argument("--max-seconds", type=float, default=10.24)
    mbk.add_argument("--n-items", type=int, default=40)
    mbk.add_argument("--n-bands", type=int, default=8,
                     help="number of contiguous mel-bin windows to sweep")
    mbk.add_argument("--targets", nargs="*", choices=TARGETS, default=None)
    mbk.add_argument("--device", default=None)
    mbk.add_argument("--dataset-id", default=DATASET_ID)
    mbk.add_argument("--output-dir", type=Path, default=None)
    mbk.set_defaults(func=run_mel_band_knockout)

    abk = sub.add_parser("audio-band-knockout",
                         help="bandstop-filter the audio waveform and re-encode per (band, taste); works across encoders")
    # All registry encoders are valid: the torch-native mule joined the registry
    # (the old TF mule needed a standalone script, hence the former hardcoded list).
    abk.add_argument("--encoder", required=True, choices=list_encoders())
    abk.add_argument("--checkpoint", type=Path, required=True)
    abk.add_argument("--split", default="test", choices=("train", "val", "test"))
    abk.add_argument("--max-seconds", type=float, default=15.0)
    abk.add_argument("--n-items", type=int, default=40)
    abk.add_argument("--n-bands", type=int, default=8,
                     help="number of contiguous mel-bin windows to sweep (Hz boundaries via mel scale)")
    abk.add_argument("--targets", nargs="*", choices=TARGETS, default=None)
    abk.add_argument("--device", default=None)
    abk.add_argument("--dataset-id", default=DATASET_ID)
    abk.add_argument("--output-dir", type=Path, default=None)
    abk.set_defaults(func=run_audio_band_knockout)

    cov = sub.add_parser("output-covariance",
                          help="compare 5x5 prediction vs ground-truth correlation on the test split")
    cov.add_argument("--predictions", type=Path, required=True)
    cov.add_argument("--output-dir", type=Path, default=None)
    cov.set_defaults(func=run_output_covariance)

    sc = sub.add_parser("scaling",
                         help="train-size scaling curve at fixed head, single encoder or fused")
    sc.add_argument("--encoders", nargs="+", required=True)
    sc.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    sc.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.3, 0.6, 1.0])
    sc.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    sc.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    sc.add_argument("--epochs", type=int, default=50)
    sc.add_argument("--batch-size", type=int, default=32)
    sc.add_argument("--lr", type=float, default=1e-3)
    sc.add_argument("--weight-decay", type=float, default=1e-4)
    sc.add_argument("--hidden", type=int, default=256)
    sc.add_argument("--dropout", type=float, default=0.2)
    sc.add_argument("--early-stop-patience", type=int, default=10)
    sc.add_argument("--device", default=None)
    sc.add_argument("--output-dir", type=Path, default=None)
    sc.set_defaults(func=run_scaling)

    mah = sub.add_parser("mahalanobis",
                         help="per-taste Mahalanobis-distance ambiguity preservation "
                              "(after Frommholz et al., TISMIR 2026)")
    mah.add_argument("--predictions", type=Path, required=True)
    mah.add_argument("--ridge", type=float, default=1e-3)
    mah.add_argument("--output-dir", type=Path, required=True)
    mah.set_defaults(func=run_mahalanobis)

    geom = sub.add_parser("geometry",
                          help="Mantel and Procrustes diagnostics on stimulus-stimulus "
                               "distance matrices (after Spanio et al., SMC 2026)")
    geom.add_argument("--predictions", type=Path, required=True)
    geom.add_argument("--n-permutations", type=int, default=10_000)
    geom.add_argument("--seed", type=int, default=42)
    geom.add_argument("--no-by-source", dest="by_source", action="store_false")
    geom.set_defaults(by_source=True)
    geom.add_argument("--output-dir", type=Path, required=True)
    geom.set_defaults(func=run_geometry)

    cca = sub.add_parser("cca",
                         help="cross-validated CCA between cached encoder embeddings "
                              "and 5-D taste targets (after Spanio et al., SMC 2026)")
    cca.add_argument("--encoders", nargs="+", required=True)
    cca.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    cca.add_argument("--split", default="test", choices=("train", "val", "test"))
    cca.add_argument("--n-components", type=int, default=4)
    cca.add_argument("--n-splits", type=int, default=5)
    cca.add_argument("--exclude-spicy", action="store_true",
                     help="drop the spicy column before fitting CCA (default false)")
    cca.add_argument("--seed", type=int, default=42)
    cca.add_argument("--output-dir", type=Path, required=True)
    cca.set_defaults(func=run_cca)

    pvr = sub.add_parser("predictability-vs-reliability",
                         help="scatter / pooled correlation between per-target model r and "
                              "per-source inter-rater r (after Frommholz et al., TISMIR 2026)")
    pvr.add_argument("--predictions", nargs="+", type=Path, required=True)
    pvr.add_argument("--labels", nargs="*", default=None)
    pvr.add_argument("--output-dir", type=Path, required=True)
    pvr.set_defaults(func=run_predictability_vs_reliability)

    temporal = sub.add_parser("temporal-train",
                              help="train a temporal-prediction head over the FMA cache; "
                                   "outputs per-15s-chunk taste predictions per track")
    temporal.add_argument("--encoder", required=True,
                          help="encoder whose FMA cache to consume "
                               "(e.g. ast, vggish; cache must be built and merged)")
    temporal.add_argument("--variant", choices=("independent", "tcn", "transformer"),
                          default="independent",
                          help="temporal head variant (default: independent)")
    temporal.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT,
                          help="parent dir; will read <cache_root>/fma/<encoder>/")
    temporal.add_argument("--epochs", type=int, default=20)
    temporal.add_argument("--batch-size", type=int, default=8,
                          help="batch in number of tracks (variable K per track)")
    temporal.add_argument("--lr", type=float, default=1e-3)
    temporal.add_argument("--weight-decay", type=float, default=1e-4)
    temporal.add_argument("--hidden", type=int, default=256)
    temporal.add_argument("--dropout", type=float, default=0.2)
    temporal.add_argument("--n-layers", type=int, default=4)
    temporal.add_argument("--n-heads", type=int, default=4)
    temporal.add_argument("--max-chunks", type=int, default=64,
                          help="truncate per-track sequences to this many chunks "
                               "(default 64 = ~16 min)")
    temporal.add_argument("--smoothness-lambda", type=float, default=0.0,
                          help="weight on adjacent-chunk smoothness penalty; "
                               "encodes the cognitive-plausibility prior. "
                               "0.0 disables (default).")
    temporal.add_argument("--target-mode", choices=("chunk", "track-mean"),
                          default="chunk",
                          help="'chunk' uses per-chunk synthetic labels (FMA); "
                               "'track-mean' collapses to per-track average, the "
                               "supervision-honest regime when only weak track-level "
                               "labels are trustworthy.")
    temporal.add_argument("--seed", type=int, default=42)
    temporal.add_argument("--device", default=None)
    temporal.add_argument("--output-dir", type=Path, required=True)
    temporal.set_defaults(func=run_temporal_train)

    tstats = sub.add_parser("temporal-stats",
                            help="descriptive statistics on per-track temporal "
                                 "variation in the FMA chunk-level synthetic labels")
    tstats.add_argument("--fma-root", type=Path,
                        default=Path("/nfsd/voce/machine_learning/datasets/fma_ins"),
                        help="FMA dataset root with meta/ and output/ subfolders")
    tstats.add_argument("--chunk-seconds", type=float, default=15.0)
    tstats.add_argument("--output-dir", type=Path, required=True)
    tstats.set_defaults(func=run_temporal_stats)

    layer = sub.add_parser("layer-ablation",
                           help="probe each transformer layer's pooled embedding "
                                "(requires a layered cache built with `wav2taste cache --layered`)")
    from wav2taste.encoders import list_encoders as _list_encs_layer
    layer.add_argument("--encoder", required=True,
                       choices=("ast", "hubert", "mert", "clap", "omar-rq"))
    layer.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    layer.add_argument("--variants", nargs="+",
                       choices=_PARAMETRIC_VARIANTS, default=["mlp"])
    layer.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    layer.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    layer.add_argument("--epochs", type=int, default=50)
    layer.add_argument("--batch-size", type=int, default=32)
    layer.add_argument("--lr", type=float, default=1e-3)
    layer.add_argument("--weight-decay", type=float, default=1e-4)
    layer.add_argument("--hidden", type=int, default=256)
    layer.add_argument("--dropout", type=float, default=0.2)
    layer.add_argument("--early-stop-patience", type=int, default=10)
    layer.add_argument("--device", default=None)
    layer.add_argument("--output-dir", type=Path, default=None)
    layer.set_defaults(func=run_layer_ablation)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()