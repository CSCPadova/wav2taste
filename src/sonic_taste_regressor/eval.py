"""Evaluate a saved checkpoint on the test split (or any split)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sonic_taste_regressor.analysis import PredictionBundle, save_prediction_bundle
from sonic_taste_regressor.cache import DEFAULT_CACHE_ROOT, cache_exists, load_cache
from sonic_taste_regressor.constants import DATASET_ID, TARGETS
from sonic_taste_regressor.data import TasteDataset, collate
from sonic_taste_regressor.encoders import build_encoder
from sonic_taste_regressor.metrics import format_table, per_column_metrics
from sonic_taste_regressor.model import TasteRegressor
from sonic_taste_regressor.train import (
    CachedEmbeddingDataset,
    apply_lora,
    cached_collate,
    predict_dataset,
)

log = logging.getLogger(__name__)


def predict_checkpoint(
    checkpoint: Path,
    split: str = "test",
    cache_root: Path = DEFAULT_CACHE_ROOT,
    dataset_id: str = DATASET_ID,
    batch_size: int = 32,
    device: str | None = None,
    label: str | None = None,
) -> PredictionBundle:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder_name = cfg["encoder"]
    use_cache = bool(cfg["use_cache"])
    target_names = tuple(cfg.get("target_names", TARGETS))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if use_cache and cache_exists(cache_root, encoder_name):
        cache = load_cache(encoder_name, root=cache_root)
        emb_dim = int(cache["meta"]["embedding_dim"])

        class _Proxy(torch.nn.Module):
            embedding_dim = emb_dim
            sample_rate = int(cache["meta"]["sample_rate"])

            def freeze(self) -> None: ...

        model = TasteRegressor(
            encoder=_Proxy(),
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            n_outputs=len(target_names),
            freeze_encoder=True,
        ).to(device)
        loader = DataLoader(
            CachedEmbeddingDataset(cache, split),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=cached_collate,
        )
        cached = True
    else:
        encoder = build_encoder(encoder_name)
        if cfg.get("tune_mode") == "lora":
            apply_lora(
                encoder,
                encoder_name=encoder_name,
                rank=int(cfg.get("lora_rank", 8)),
                alpha=int(cfg.get("lora_alpha", 16)),
                dropout=float(cfg.get("lora_dropout", 0.1)),
            )
        model = TasteRegressor(
            encoder=encoder,
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            n_outputs=len(target_names),
            freeze_encoder=bool(cfg.get("freeze_encoder", False)),
        ).to(device)
        loader = DataLoader(
            TasteDataset(split, target_sr=encoder.sample_rate, max_seconds=cfg["max_seconds"], dataset_id=dataset_id),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        cached = False

    model.load_state_dict(state["state_dict"])
    result = predict_dataset(model, loader, device, cached=cached, target_names=target_names)
    return PredictionBundle(
        ids=result["ids"],
        target_names=target_names,
        predictions=result["predictions"],
        targets=result["targets"],
        masks=result["masks"],
        split=split,
        dataset_id=dataset_id,
        label=label or checkpoint.parent.name,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a saved taste regressor.")
    p.add_argument("--checkpoint", type=Path, required=True, help="path to best.pt")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--label", default=None, help="optional label stored in exported predictions")
    p.add_argument("--save-predictions", type=Path, default=None, help="optional .npz path for raw predictions")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    bundle = predict_checkpoint(
        checkpoint=args.checkpoint,
        split=args.split,
        cache_root=args.cache_root,
        dataset_id=args.dataset_id,
        batch_size=args.batch_size,
        device=args.device,
        label=args.label,
    )
    metrics = per_column_metrics(
        bundle.predictions,
        bundle.targets,
        bundle.masks,
        target_names=bundle.target_names,
    )
    loss = float(((bundle.predictions - bundle.targets) ** 2 * bundle.masks).sum() / max(bundle.masks.sum(), 1.0))
    print(f"split={args.split} loss={loss:.4f}")
    print(format_table(metrics, bundle.target_names))
    print(json.dumps(metrics, indent=2))

    if args.save_predictions is not None:
        save_prediction_bundle(args.save_predictions, bundle)
        log.info("wrote %s", args.save_predictions)


if __name__ == "__main__":
    main()
