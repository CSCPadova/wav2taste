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
from sonic_taste_regressor.eval import predict_checkpoint
from sonic_taste_regressor.losses import freq_balanced_weights, masked_mse, weighted_masked_mse
from sonic_taste_regressor.metrics import METRIC_KEYS, format_table, macro_metrics, per_column_metrics
from sonic_taste_regressor.train import (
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

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()