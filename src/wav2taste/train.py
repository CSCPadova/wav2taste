"""Train an MLP head on top of cached encoder embeddings.

Default workflow:

    wav2taste cache --encoder clap          # one-time: precompute embeddings
    wav2taste train --encoder clap          # fast: trains only the head

The cache makes the training step encoder-agnostic, so ablations differ only
in which embedding tensor we read from disk. To fine-tune the encoder
end-to-end, pass ``--no-cache --no-freeze``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader, Dataset

from wav2taste.cache import (
    DEFAULT_CACHE_ROOT,
    build_cache,
    cache_exists,
    load_cache,
)
from wav2taste.constants import DATASET_ID, TARGETS
from wav2taste.data import Sample, TasteDataset, collate
from wav2taste.encoders import build_encoder, list_encoders
from wav2taste.losses import freq_balanced_weights, masked_mse, weighted_masked_mse
from wav2taste.metrics import format_table, macro_metrics, per_column_metrics
from wav2taste.model import TasteRegressor

log = logging.getLogger(__name__)

PEFT_TARGET_MODULES: dict[str, list[str]] = {
    "ast": ["query", "key", "value"],
    "clap": ["q_proj", "k_proj", "v_proj"],
    "hubert": ["q_proj", "k_proj", "v_proj"],
    "mert": ["q_proj", "k_proj", "v_proj"],
}


@dataclass
class TrainConfig:
    encoder: str
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    encoder_lr: float | None = None
    weight_decay: float = 1e-4
    hidden: int = 256
    dropout: float = 0.2
    seed: int = 42
    use_cache: bool = True
    freeze_encoder: bool = True
    tune_mode: str = "frozen"
    target_names: tuple[str, ...] = TARGETS
    balance_targets: bool = False
    max_seconds: float = 15.0
    output_dir: Path = Path("runs")
    cache_root: Path = DEFAULT_CACHE_ROOT
    dataset_id: str = DATASET_ID
    device: str | None = None
    early_stop_patience: int = 10
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    # When True, build the encoder with random weights instead of loading
    # pretrained ones. Forces a non-cached, full-FT run. Used for the scratch
    # control that isolates pretraining gain from architecture gain.
    from_scratch: bool = False
    # When set, replaces the cache's split_index for "train"/"val"/"test" with
    # caller-supplied id lists. Used by k-fold to reuse a single cache across
    # folds without rebuilding embeddings.
    split_overrides: dict[str, list[str]] | None = None


class CachedEmbeddingDataset(Dataset):
    """Reads precomputed embeddings + masked targets from the cache."""

    def __init__(self, cache: dict, split: str, ids: list[str] | None = None) -> None:
        self.ids = list(ids) if ids is not None else list(cache["split_index"][split])
        self.emb = cache["embeddings"]
        self.tgt = cache["targets"]
        self.msk = cache["masks"]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        sid = self.ids[idx]
        return {
            "id": sid,
            "embedding": self.emb[sid],
            "targets": self.tgt[sid],
            "mask": self.msk[sid],
        }


def cached_collate(batch: list[dict]) -> dict:
    return {
        "id": [b["id"] for b in batch],
        "embedding": torch.stack([b["embedding"] for b in batch]),
        "targets": torch.stack([b["targets"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def target_indices(target_names: Sequence[str]) -> list[int]:
    return [TARGETS.index(name) for name in target_names]


def slice_targets(
    targets: Tensor,
    mask: Tensor,
    target_names: Sequence[str],
) -> tuple[Tensor, Tensor]:
    idx = target_indices(target_names)
    return targets[:, idx], mask[:, idx]


def dataset_masks(dataset: Dataset, target_names: Sequence[str]) -> Tensor:
    masks: list[Tensor] = []
    idx = target_indices(target_names)
    for item in dataset:
        if isinstance(item, dict):
            mask = item["mask"]
        elif isinstance(item, Sample):
            mask = item.mask
        else:
            raise TypeError(f"unsupported dataset item type: {type(item)!r}")
        masks.append(mask[idx])
    return torch.stack(masks)


def infer_tune_mode(
    tune_mode: str | None,
    freeze_encoder: bool,
) -> str:
    if tune_mode is not None:
        return tune_mode
    return "frozen" if freeze_encoder else "full"


def apply_lora(
    encoder: nn.Module,
    encoder_name: str,
    rank: int,
    alpha: int,
    dropout: float,
) -> None:
    target_modules = PEFT_TARGET_MODULES.get(encoder_name)
    if not target_modules:
        raise ValueError(
            f"LoRA is not configured for encoder {encoder_name!r}; supported: {sorted(PEFT_TARGET_MODULES)}",
        )
    backbone = getattr(encoder, "model", None)
    if backbone is None:
        raise ValueError(f"encoder {encoder_name!r} does not expose a `.model` backbone for LoRA")
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as e:
        raise ImportError(
            "LoRA tuning requires the optional 'peft' dependency. Run `uv sync` after updating dependencies.",
        ) from e

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=target_modules,
    )
    encoder.model = get_peft_model(backbone, config)
    log.info("enabled LoRA on %s with target modules %s", encoder_name, target_modules)


def predict_dataset(
    model: TasteRegressor,
    loader: DataLoader,
    device: str,
    cached: bool,
    target_names: Sequence[str],
) -> dict[str, object]:
    model.eval()
    ids: list[str] = []
    preds: list[Tensor] = []
    targets: list[Tensor] = []
    masks: list[Tensor] = []
    total_loss = 0.0
    n_obs = 0
    with torch.no_grad():
        for batch in loader:
            tgt, msk = slice_targets(batch["targets"], batch["mask"], target_names)
            tgt = tgt.to(device)
            msk = msk.to(device)
            if cached:
                emb = batch["embedding"].to(device)
                pred = model.forward_from_embedding(emb)
            else:
                wav = batch["audio"].to(device)
                pred = model(wav)
            loss = masked_mse(pred, tgt, msk)
            n = int(msk.sum().item())
            total_loss += float(loss.item()) * n
            n_obs += n
            ids.extend(batch["id"])
            preds.append(pred.cpu())
            targets.append(tgt.cpu())
            masks.append(msk.cpu())

    pred_np = torch.cat(preds).numpy()
    target_np = torch.cat(targets).numpy()
    mask_np = torch.cat(masks).numpy()
    metrics = per_column_metrics(pred_np, target_np, mask_np, target_names=target_names)
    return {
        "ids": ids,
        "predictions": pred_np,
        "targets": target_np,
        "masks": mask_np,
        "loss": total_loss / max(n_obs, 1),
        "metrics": metrics,
        "macro_metrics": macro_metrics(metrics),
    }


def evaluate(
    model: TasteRegressor,
    loader: DataLoader,
    device: str,
    cached: bool,
    target_names: Sequence[str] = TARGETS,
) -> tuple[float, dict[str, dict[str, float]]]:
    result = predict_dataset(model, loader, device, cached, target_names)
    return float(result["loss"]), result["metrics"]  # type: ignore[return-value]


def train_one_run(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tune_mode = infer_tune_mode(cfg.tune_mode, cfg.freeze_encoder)
    if cfg.use_cache and tune_mode != "frozen":
        raise ValueError("cached training is only valid when tune_mode='frozen'")
    log.info(
        "device=%s encoder=%s use_cache=%s tune_mode=%s targets=%s",
        device,
        cfg.encoder,
        cfg.use_cache,
        tune_mode,
        ",".join(cfg.target_names),
    )

    if cfg.use_cache:
        if not cache_exists(cfg.cache_root, cfg.encoder):
            log.info("cache missing; building it now")
            build_cache(
                cfg.encoder,
                root=cfg.cache_root,
                max_seconds=cfg.max_seconds,
                device=device,
                dataset_id=cfg.dataset_id,
            )
        cache = load_cache(cfg.encoder, root=cfg.cache_root)
        emb_dim = int(cache["meta"]["embedding_dim"])

        # We only need the encoder for its embedding_dim metadata.
        # Build a lightweight stand-in to wrap the head.
        class _EmbDimOnly(nn.Module):
            embedding_dim = emb_dim
            sample_rate = int(cache["meta"]["sample_rate"])

            def freeze(self) -> None: ...

            def forward(self, x: Tensor) -> Tensor:  # pragma: no cover
                raise RuntimeError("encoder not loaded; using cached embeddings")

        encoder_proxy = _EmbDimOnly()
        model = TasteRegressor(
            encoder=encoder_proxy,
            hidden=cfg.hidden,
            dropout=cfg.dropout,
            n_outputs=len(cfg.target_names),
            freeze_encoder=True,
        ).to(device)

        def _ids_for(split_name: str) -> list[str] | None:
            if cfg.split_overrides is None:
                return None
            return cfg.split_overrides.get(split_name)

        train_loader = DataLoader(
            CachedEmbeddingDataset(cache, "train", ids=_ids_for("train")),
            batch_size=cfg.batch_size, shuffle=True, collate_fn=cached_collate,
        )
        val_loader = DataLoader(
            CachedEmbeddingDataset(cache, "val", ids=_ids_for("val")),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=cached_collate,
        )
        test_loader = DataLoader(
            CachedEmbeddingDataset(cache, "test", ids=_ids_for("test")),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=cached_collate,
        )
    else:
        if cfg.split_overrides is not None:
            raise ValueError(
                "split_overrides is only supported with use_cache=True (frozen tune mode); "
                "k-fold over raw audio would need encoder re-runs per fold.",
            )
        encoder_kwargs: dict[str, object] = {}
        if cfg.from_scratch:
            if cfg.encoder != "ast":
                raise ValueError(
                    f"from_scratch is currently only wired for the 'ast' encoder, got {cfg.encoder!r}",
                )
            encoder_kwargs["from_scratch"] = True
            log.info("from_scratch=True: building %s with random weights", cfg.encoder)
        encoder = build_encoder(cfg.encoder, **encoder_kwargs)
        if tune_mode == "lora":
            apply_lora(
                encoder,
                encoder_name=cfg.encoder,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
            )
        model = TasteRegressor(
            encoder=encoder,
            hidden=cfg.hidden,
            dropout=cfg.dropout,
            n_outputs=len(cfg.target_names),
            freeze_encoder=(tune_mode == "frozen"),
        ).to(device)
        train_loader = DataLoader(
            TasteDataset(
                "train",
                target_sr=encoder.sample_rate,
                max_seconds=cfg.max_seconds,
                dataset_id=cfg.dataset_id,
            ),
            batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
        )
        val_loader = DataLoader(
            TasteDataset("val", target_sr=encoder.sample_rate, max_seconds=cfg.max_seconds, dataset_id=cfg.dataset_id),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=collate,
        )
        test_loader = DataLoader(
            TasteDataset("test", target_sr=encoder.sample_rate, max_seconds=cfg.max_seconds, dataset_id=cfg.dataset_id),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=collate,
        )

    target_weights: Tensor | None = None
    if cfg.balance_targets:
        all_masks = dataset_masks(train_loader.dataset, cfg.target_names)  # type: ignore[arg-type]
        target_weights = freq_balanced_weights(all_masks).to(device)
        log.info("target weights: %s", dict(zip(cfg.target_names, target_weights.cpu().tolist())))

    head_params: list[nn.Parameter] = []
    encoder_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder_params.append(param)
        else:
            head_params.append(param)
    optimizer = optim.AdamW(
        [
            *(
                [{"params": head_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
                if head_params else []
            ),
            *(
                [{
                    "params": encoder_params,
                    "lr": cfg.encoder_lr or cfg.lr,
                    "weight_decay": cfg.weight_decay,
                }]
                if encoder_params else []
            ),
        ]
    )

    best_val = float("inf")
    best_path = cfg.output_dir / "best.pt"
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n_obs = 0
        for batch in train_loader:
            tgt, msk = slice_targets(batch["targets"], batch["mask"], cfg.target_names)
            tgt = tgt.to(device)
            msk = msk.to(device)
            if cfg.use_cache:
                emb = batch["embedding"].to(device)
                pred = model.forward_from_embedding(emb)
            else:
                wav = batch["audio"].to(device)
                pred = model(wav)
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
        val_loss, val_metrics = evaluate(
            model,
            val_loader,
            device,
            cached=cfg.use_cache,
            target_names=cfg.target_names,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log.info("epoch %3d  train=%.4f  val=%.4f", epoch, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            config = asdict(cfg) | {
                "output_dir": str(cfg.output_dir),
                "cache_root": str(cfg.cache_root),
            }
            torch.save({"state_dict": model.state_dict(), "config": config}, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                log.info("early stop at epoch %d", epoch)
                break

    # Final evaluation on test using best checkpoint.
    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    test_result = predict_dataset(model, test_loader, device, cached=cfg.use_cache, target_names=cfg.target_names)
    val_result = predict_dataset(model, val_loader, device, cached=cfg.use_cache, target_names=cfg.target_names)
    test_loss = float(test_result["loss"])
    test_metrics = test_result["metrics"]
    val_loss = float(val_result["loss"])
    val_metrics = val_result["metrics"]

    print()
    print("VAL")
    print(format_table(val_metrics, cfg.target_names))
    print()
    print("TEST")
    print(format_table(test_metrics, cfg.target_names))

    summary = {
        "config": asdict(cfg) | {"output_dir": str(cfg.output_dir), "cache_root": str(cfg.cache_root)},
        "target_names": list(cfg.target_names),
        "tune_mode": tune_mode,
        "best_val_loss": best_val,
        "test_loss": test_loss,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "val_macro_metrics": val_result["macro_metrics"],
        "test_metrics": test_metrics,
        "test_macro_metrics": test_result["macro_metrics"],
        "history": history,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def add_train_args(parser: argparse.ArgumentParser, *, include_encoder: bool = True) -> None:
    """Register the shared training arguments (single source of truth for `train` and `study`)."""
    if include_encoder:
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


def main() -> None:
    p = argparse.ArgumentParser(description="Train the taste regressor head.")
    add_train_args(p)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--from-scratch", action="store_true",
                   help="instantiate encoder with random weights (control for pretraining)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = args.output_dir or Path("runs") / args.encoder
    tune_mode = infer_tune_mode(args.tune_mode, args.freeze_encoder)
    cfg = TrainConfig(
        encoder=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        dropout=args.dropout,
        seed=args.seed,
        use_cache=(args.use_cache if tune_mode == "frozen" else False),
        freeze_encoder=(args.freeze_encoder if tune_mode == "frozen" else False),
        tune_mode=tune_mode,
        target_names=tuple(args.targets),
        balance_targets=args.balance_targets,
        max_seconds=args.max_seconds,
        output_dir=out,
        cache_root=args.cache_root,
        dataset_id=args.dataset_id,
        device=args.device,
        early_stop_patience=args.early_stop_patience,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        from_scratch=args.from_scratch,
    )
    train_one_run(cfg)


if __name__ == "__main__":
    main()
