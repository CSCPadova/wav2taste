"""Precompute and store frozen-encoder embeddings to disk.

Why: with frozen encoders, the audio side is a constant function. Computing
embeddings once and reusing them across training runs (different heads,
seeds, hyperparameters) speeds up ablation iteration by ~100x.

Layout::

    cache_dir/
      <encoder_name>/
        embeddings.pt   # dict id -> (embedding_dim,) float32 tensor
        targets.pt      # dict id -> (5,) float32 tensor
        masks.pt        # dict id -> (5,) float32 tensor
        meta.json       # encoder name, sample_rate, embedding_dim, created_at
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from sonic_taste_regressor.constants import DATASET_ID
from sonic_taste_regressor.data import TasteDataset, collate
from sonic_taste_regressor.encoders import build_encoder, list_encoders

log = logging.getLogger(__name__)

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "sonic-taste-regressor"


def cache_paths(root: Path, encoder_name: str) -> dict[str, Path]:
    base = root / encoder_name
    return {
        "embeddings": base / "embeddings.pt",
        "targets": base / "targets.pt",
        "masks": base / "masks.pt",
        "meta": base / "meta.json",
        "split_index": base / "split_index.json",
    }


def cache_exists(root: Path, encoder_name: str) -> bool:
    return all(p.exists() for p in cache_paths(root, encoder_name).values())


def build_cache(
    encoder_name: str,
    root: Path = DEFAULT_CACHE_ROOT,
    batch_size: int = 4,
    device: str | None = None,
    max_seconds: float | None = 15.0,
    dataset_id: str = DATASET_ID,
    encoder_kwargs: dict[str, Any] | None = None,
) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(encoder_name, **(encoder_kwargs or {})).to(device)
    encoder.freeze()

    paths = cache_paths(root, encoder_name)
    paths["embeddings"].parent.mkdir(parents=True, exist_ok=True)

    embeddings: dict[str, Tensor] = {}
    targets: dict[str, Tensor] = {}
    masks: dict[str, Tensor] = {}
    split_index: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for split in ("train", "val", "test"):
        ds = TasteDataset(
            split=split,
            target_sr=encoder.sample_rate,
            max_seconds=max_seconds,
            dataset_id=dataset_id,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
        for batch in tqdm(loader, desc=f"{encoder_name}/{split}"):
            audio = batch["audio"].to(device)
            with torch.no_grad():
                emb = encoder(audio).detach().to("cpu", dtype=torch.float32)
            for i, sid in enumerate(batch["id"]):
                embeddings[sid] = emb[i]
                targets[sid] = batch["targets"][i].clone()
                masks[sid] = batch["mask"][i].clone()
                split_index[split].append(sid)

    torch.save(embeddings, paths["embeddings"])
    torch.save(targets, paths["targets"])
    torch.save(masks, paths["masks"])
    paths["split_index"].write_text(json.dumps(split_index, indent=2))
    paths["meta"].write_text(
        json.dumps(
            {
                "encoder": encoder_name,
                "embedding_dim": encoder.embedding_dim,
                "sample_rate": encoder.sample_rate,
                "max_seconds": max_seconds,
                "n_items": len(embeddings),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
    )
    log.info("cached %d items to %s", len(embeddings), paths["embeddings"].parent)


def load_cache(
    encoder_name: str, root: Path = DEFAULT_CACHE_ROOT
) -> dict[str, Any]:
    paths = cache_paths(root, encoder_name)
    if not cache_exists(root, encoder_name):
        raise FileNotFoundError(
            f"no cache for {encoder_name!r}; run `sonic-taste-cache --encoder {encoder_name}` first",
        )
    return {
        "embeddings": torch.load(paths["embeddings"], weights_only=False),
        "targets": torch.load(paths["targets"], weights_only=False),
        "masks": torch.load(paths["masks"], weights_only=False),
        "split_index": json.loads(paths["split_index"].read_text()),
        "meta": json.loads(paths["meta"].read_text()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute frozen-encoder embeddings.")
    p.add_argument("--encoder", required=True, choices=list_encoders())
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--device", default=None)
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--force", action="store_true", help="rebuild even if cache exists")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if cache_exists(args.cache_root, args.encoder) and not args.force:
        print(f"cache already exists for {args.encoder!r}; pass --force to rebuild")
        return

    build_cache(
        encoder_name=args.encoder,
        root=args.cache_root,
        batch_size=args.batch_size,
        max_seconds=args.max_seconds,
        device=args.device,
        dataset_id=args.dataset_id,
    )


if __name__ == "__main__":
    main()
