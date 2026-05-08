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

from sonic_taste_regressor.analysis import (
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
from sonic_taste_regressor.cache import DEFAULT_CACHE_ROOT, build_cache, cache_exists, load_cache
from sonic_taste_regressor.constants import DATASET_ID, TARGETS
from sonic_taste_regressor.diagnostics import (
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
from sonic_taste_regressor.eval import predict_checkpoint
from sonic_taste_regressor.losses import freq_balanced_weights, masked_mse, weighted_masked_mse
from sonic_taste_regressor.metrics import METRIC_KEYS, format_table, macro_metrics, per_column_metrics
from sonic_taste_regressor.train import (
    CachedEmbeddingDataset,
    TrainConfig,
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


def _add_train_args(parser: argparse.ArgumentParser, include_encoder: bool = True) -> None:
    if include_encoder:
        from sonic_taste_regressor.encoders import list_encoders

        parser.add_argument("--encoder", required=True, choices=list_encoders())
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--tune-mode", choices=("frozen", "full", "lora"), default=None)
    parser.add_argument("--no-cache", dest="use_cache", action="store_false")
    parser.add_argument("--no-freeze", dest="freeze_encoder", action="store_false")
    parser.add_argument("--balance-targets", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--device", default=None)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)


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


class GatedFusionRegressor(nn.Module):
    def __init__(self, input_dims: dict[str, int], hidden: int, dropout: float, n_outputs: int) -> None:
        super().__init__()
        self.names = list(input_dims)
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden),
                    nn.GELU(),
                )
                for name, dim in input_dims.items()
            }
        )
        total_dim = sum(input_dims.values())
        self.gate = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(self.names) * n_outputs),
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, 1),
                )
                for _ in range(n_outputs)
            ]
        )

    def forward(self, embeddings: dict[str, Tensor]) -> Tensor:
        projected = [self.projections[name](embeddings[name]) for name in self.names]
        stacked = torch.stack(projected, dim=1)
        fused_input = torch.cat([embeddings[name] for name in self.names], dim=1)
        n_outputs = len(self.heads)
        gate_logits = self.gate(fused_input).view(fused_input.shape[0], n_outputs, len(self.names))
        weights = torch.softmax(gate_logits, dim=-1)
        context = torch.einsum("bte,beh->bth", weights, stacked)
        outputs = [head(context[:, i, :]) for i, head in enumerate(self.heads)]
        return torch.sigmoid(torch.cat(outputs, dim=1))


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
    Cells with no human-ceiling measurement (brayan, tasty-musicgen→spicy) are
    listed under `unavailable_cells` and excluded from per-cell ratios.
    """
    from sonic_taste_regressor.inter_rater import (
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
    from sonic_taste_regressor.cka import pairwise_cka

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
    from sonic_taste_regressor.probes import (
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
    from sonic_taste_regressor.encoders.ast_encoder import ASTEncoder
    from sonic_taste_regressor.model import TasteRegressor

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

    from sonic_taste_regressor.data import TasteDataset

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
    from sonic_taste_regressor.encoders import build_encoder
    from sonic_taste_regressor.model import TasteRegressor
    from sonic_taste_regressor.synthesis import (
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
    from sonic_taste_regressor.inter_rater import INTER_RATER_R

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


def run_layer_ablation(args: argparse.Namespace) -> None:
    """Probe each transformer layer with the same MLP head used elsewhere."""
    from sonic_taste_regressor.cache import load_layered_cache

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
    from sonic_taste_regressor.encoders.ast_encoder import ASTEncoder
    from sonic_taste_regressor.model import TasteRegressor

    out = args.output_dir or Path("runs") / "ast_head_knockout"
    out.mkdir(parents=True, exist_ok=True)
    target_names = tuple(args.targets) if args.targets else TARGETS
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ASTEncoder()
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

    ds = TasteDataset(args.split, sample_rate=encoder.sample_rate,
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
    from sonic_taste_regressor.encoders import list_encoders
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

    layer = sub.add_parser("layer-ablation",
                           help="probe each transformer layer's pooled embedding "
                                "(requires a layered cache built with `sonic-taste-cache --layered`)")
    from sonic_taste_regressor.encoders import list_encoders as _list_encs_layer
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