"""Train an MLP head on top of cached encoder embeddings.

Default workflow:

    sonic-taste-cache --encoder clap          # one-time: precompute embeddings
    sonic-taste-train --encoder clap          # fast: trains only the head

The cache makes the training step encoder-agnostic, so ablations differ only
in which embedding tensor we read from disk. To fine-tune the encoder
end-to-end, pass ``--no-cache --no-freeze``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader, Dataset

from sonic_taste_regressor.cache import (
    DEFAULT_CACHE_ROOT,
    build_cache,
    cache_exists,
    load_cache,
)
from sonic_taste_regressor.constants import DATASET_ID, TARGETS
from sonic_taste_regressor.data import TasteDataset, collate
from sonic_taste_regressor.encoders import build_encoder, list_encoders
from sonic_taste_regressor.losses import freq_balanced_weights, masked_mse, weighted_masked_mse
from sonic_taste_regressor.metrics import format_table, per_column_metrics
from sonic_taste_regressor.model import TasteRegressor

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    encoder: str
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 256
    dropout: float = 0.2
    seed: int = 42
    use_cache: bool = True
    freeze_encoder: bool = True
    balance_targets: bool = False
    max_seconds: float = 15.0
    output_dir: Path = Path("runs")
    cache_root: Path = DEFAULT_CACHE_ROOT
    dataset_id: str = DATASET_ID
    device: str | None = None
    early_stop_patience: int = 10


class CachedEmbeddingDataset(Dataset):
    """Reads precomputed embeddings + masked targets from the cache."""

    def __init__(self, cache: dict, split: str) -> None:
        self.ids = cache["split_index"][split]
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


def evaluate(
    model: TasteRegressor,
    loader: DataLoader,
    device: str,
    cached: bool,
) -> tuple[float, dict[str, dict[str, float]]]:
    model.eval()
    preds: list[Tensor] = []
    targets: list[Tensor] = []
    masks: list[Tensor] = []
    total_loss = 0.0
    n_obs = 0
    with torch.no_grad():
        for batch in loader:
            tgt = batch["targets"].to(device)
            msk = batch["mask"].to(device)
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
            preds.append(pred.cpu())
            targets.append(tgt.cpu())
            masks.append(msk.cpu())

    avg_loss = total_loss / max(n_obs, 1)
    metrics = per_column_metrics(
        torch.cat(preds).numpy(),
        torch.cat(targets).numpy(),
        torch.cat(masks).numpy(),
    )
    return avg_loss, metrics


def train_one_run(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device=%s encoder=%s use_cache=%s", device, cfg.encoder, cfg.use_cache)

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
            freeze_encoder=True,
        ).to(device)
        train_loader = DataLoader(
            CachedEmbeddingDataset(cache, "train"),
            batch_size=cfg.batch_size, shuffle=True, collate_fn=cached_collate,
        )
        val_loader = DataLoader(
            CachedEmbeddingDataset(cache, "val"),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=cached_collate,
        )
        test_loader = DataLoader(
            CachedEmbeddingDataset(cache, "test"),
            batch_size=cfg.batch_size, shuffle=False, collate_fn=cached_collate,
        )
    else:
        encoder = build_encoder(cfg.encoder)
        model = TasteRegressor(
            encoder=encoder,
            hidden=cfg.hidden,
            dropout=cfg.dropout,
            freeze_encoder=cfg.freeze_encoder,
        ).to(device)
        train_loader = DataLoader(
            TasteDataset("train", target_sr=encoder.sample_rate, max_seconds=cfg.max_seconds, dataset_id=cfg.dataset_id),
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
        all_masks = torch.stack([b["mask"] for b in train_loader.dataset])  # type: ignore[attr-defined]
        target_weights = freq_balanced_weights(all_masks).to(device)
        log.info("target weights: %s", dict(zip(TARGETS, target_weights.cpu().tolist())))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = float("inf")
    best_path = cfg.output_dir / "best.pt"
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n_obs = 0
        for batch in train_loader:
            tgt = batch["targets"].to(device)
            msk = batch["mask"].to(device)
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
        val_loss, val_metrics = evaluate(model, val_loader, device, cached=cfg.use_cache)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log.info("epoch %3d  train=%.4f  val=%.4f", epoch, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg) | {"output_dir": str(cfg.output_dir), "cache_root": str(cfg.cache_root)}}, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                log.info("early stop at epoch %d", epoch)
                break

    # Final evaluation on test using best checkpoint.
    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    test_loss, test_metrics = evaluate(model, test_loader, device, cached=cfg.use_cache)
    val_loss, val_metrics = evaluate(model, val_loader, device, cached=cfg.use_cache)

    print()
    print("VAL")
    print(format_table(val_metrics))
    print()
    print("TEST")
    print(format_table(test_metrics))

    summary = {
        "config": asdict(cfg) | {"output_dir": str(cfg.output_dir), "cache_root": str(cfg.cache_root)},
        "best_val_loss": best_val,
        "test_loss": test_loss,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train the taste regressor head.")
    p.add_argument("--encoder", required=True, choices=list_encoders())
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-cache", dest="use_cache", action="store_false")
    p.add_argument("--no-freeze", dest="freeze_encoder", action="store_false")
    p.add_argument("--balance-targets", action="store_true")
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--device", default=None)
    p.add_argument("--early-stop-patience", type=int, default=10)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = args.output_dir or Path("runs") / args.encoder
    cfg = TrainConfig(
        encoder=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        dropout=args.dropout,
        seed=args.seed,
        use_cache=args.use_cache,
        freeze_encoder=args.freeze_encoder,
        balance_targets=args.balance_targets,
        max_seconds=args.max_seconds,
        output_dir=out,
        cache_root=args.cache_root,
        dataset_id=args.dataset_id,
        device=args.device,
        early_stop_patience=args.early_stop_patience,
    )
    train_one_run(cfg)


if __name__ == "__main__":
    main()
