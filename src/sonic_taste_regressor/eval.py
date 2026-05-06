"""Evaluate a saved checkpoint on the test split (or any split)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sonic_taste_regressor.cache import DEFAULT_CACHE_ROOT, cache_exists, load_cache
from sonic_taste_regressor.constants import DATASET_ID
from sonic_taste_regressor.data import TasteDataset, collate
from sonic_taste_regressor.encoders import build_encoder
from sonic_taste_regressor.metrics import format_table, per_column_metrics
from sonic_taste_regressor.model import TasteRegressor
from sonic_taste_regressor.train import (
    CachedEmbeddingDataset,
    cached_collate,
    evaluate,
)

log = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a saved taste regressor.")
    p.add_argument("--checkpoint", type=Path, required=True, help="path to best.pt")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder_name = cfg["encoder"]
    use_cache = cfg["use_cache"]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if use_cache and cache_exists(args.cache_root, encoder_name):
        cache = load_cache(encoder_name, root=args.cache_root)
        emb_dim = int(cache["meta"]["embedding_dim"])

        class _Proxy(torch.nn.Module):
            embedding_dim = emb_dim
            sample_rate = int(cache["meta"]["sample_rate"])

            def freeze(self) -> None: ...

        model = TasteRegressor(
            encoder=_Proxy(),
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            freeze_encoder=True,
        ).to(device)
        loader = DataLoader(
            CachedEmbeddingDataset(cache, args.split),
            batch_size=args.batch_size, shuffle=False, collate_fn=cached_collate,
        )
        cached = True
    else:
        encoder = build_encoder(encoder_name)
        model = TasteRegressor(
            encoder=encoder,
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            freeze_encoder=cfg["freeze_encoder"],
        ).to(device)
        loader = DataLoader(
            TasteDataset(args.split, target_sr=encoder.sample_rate, max_seconds=cfg["max_seconds"], dataset_id=args.dataset_id),
            batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        )
        cached = False

    model.load_state_dict(state["state_dict"])
    loss, metrics = evaluate(model, loader, device, cached=cached)
    print(f"split={args.split} loss={loss:.4f}")
    print(format_table(metrics))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
