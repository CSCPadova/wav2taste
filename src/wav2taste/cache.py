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
import contextlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from wav2taste.constants import DATASET_ID
from wav2taste.data import TasteDataset, collate
from wav2taste.encoders import build_encoder, list_encoders

log = logging.getLogger(__name__)

# ponytail: keep using a pre-rename cache if that's the only one present, so the
# project rename (sonic-taste-regressor -> wav2taste) does not orphan caches that
# took GPU-days to build. New installs use the wav2taste path.
_LEGACY_CACHE_ROOT = Path.home() / ".cache" / "sonic-taste-regressor"
_CACHE_ROOT = Path.home() / ".cache" / "wav2taste"
DEFAULT_CACHE_ROOT = (
    _LEGACY_CACHE_ROOT
    if _LEGACY_CACHE_ROOT.exists() and not _CACHE_ROOT.exists()
    else _CACHE_ROOT
)


def cache_paths(root: Path, encoder_name: str) -> dict[str, Path]:
    base = root / encoder_name
    return {
        "embeddings": base / "embeddings.pt",
        "embeddings_layered": base / "embeddings_layered.pt",  # optional
        "targets": base / "targets.pt",
        "masks": base / "masks.pt",
        "meta": base / "meta.json",
        "split_index": base / "split_index.json",
    }


def cache_exists(root: Path, encoder_name: str) -> bool:
    """The pooled cache is the canonical one; the layered cache is optional."""
    paths = cache_paths(root, encoder_name)
    required = ("embeddings", "targets", "masks", "meta", "split_index")
    return all(paths[k].exists() for k in required)


def layered_cache_exists(root: Path, encoder_name: str) -> bool:
    """True iff a per-layer cache has been produced for this encoder."""
    return cache_paths(root, encoder_name)["embeddings_layered"].exists()


def build_cache(
    encoder_name: str,
    root: Path = DEFAULT_CACHE_ROOT,
    batch_size: int = 4,
    device: str | None = None,
    max_seconds: float | None = 15.0,
    dataset_id: str = DATASET_ID,
    encoder_kwargs: dict[str, Any] | None = None,
    layered: bool = False,
    num_workers: int = 0,
    amp: bool = False,
) -> None:
    """Precompute frozen-encoder embeddings.

    If ``layered=True`` the encoder must implement ``forward_layered`` (the 5
    transformer-based encoders do); a parallel ``embeddings_layered.pt`` is
    written next to the pooled ``embeddings.pt`` and ``meta.json`` learns an
    extra ``n_layers`` field.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(encoder_name, **(encoder_kwargs or {})).to(device)
    encoder.freeze()
    use_amp = amp and str(device).startswith("cuda")

    if layered and not hasattr(encoder, "forward_layered"):
        raise ValueError(
            f"encoder {encoder_name!r} does not implement forward_layered; "
            "layered caching is currently supported for transformer-based encoders only "
            "(ast, hubert, mert, clap, omar-rq).",
        )

    paths = cache_paths(root, encoder_name)
    paths["embeddings"].parent.mkdir(parents=True, exist_ok=True)

    embeddings: dict[str, Tensor] = {}
    embeddings_layered: dict[str, Tensor] = {}
    targets: dict[str, Tensor] = {}
    masks: dict[str, Tensor] = {}
    split_index: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    n_layers: int | None = None

    for split in ("train", "val", "test"):
        ds = TasteDataset(
            split=split,
            target_sr=encoder.sample_rate,
            max_seconds=max_seconds,
            dataset_id=dataset_id,
        )
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
            num_workers=num_workers, pin_memory=str(device).startswith("cuda"),
            persistent_workers=num_workers > 0,
        )
        for batch in tqdm(loader, desc=f"{encoder_name}/{split}"):
            audio = batch["audio"].to(device)
            autocast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_amp else contextlib.nullcontext()
            )
            with torch.no_grad(), autocast:
                emb = encoder(audio).detach().to("cpu", dtype=torch.float32)
                emb_layered = None
                if layered:
                    emb_layered = encoder.forward_layered(audio).detach().to("cpu", dtype=torch.float32)
                    n_layers = int(emb_layered.shape[1]) if n_layers is None else n_layers
            for i, sid in enumerate(batch["id"]):
                embeddings[sid] = emb[i]
                if emb_layered is not None:
                    embeddings_layered[sid] = emb_layered[i]
                targets[sid] = batch["targets"][i].clone()
                masks[sid] = batch["mask"][i].clone()
                split_index[split].append(sid)

    torch.save(embeddings, paths["embeddings"])
    if layered:
        torch.save(embeddings_layered, paths["embeddings_layered"])
    torch.save(targets, paths["targets"])
    torch.save(masks, paths["masks"])
    paths["split_index"].write_text(json.dumps(split_index, indent=2))
    meta: dict[str, Any] = {
        "encoder": encoder_name,
        "embedding_dim": encoder.embedding_dim,
        "sample_rate": encoder.sample_rate,
        "max_seconds": max_seconds,
        "n_items": len(embeddings),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if layered and n_layers is not None:
        meta["n_layers"] = n_layers
    paths["meta"].write_text(json.dumps(meta, indent=2))
    log.info("cached %d items to %s%s", len(embeddings), paths["embeddings"].parent,
             f" (with {n_layers} layers)" if layered else "")


def load_cache(
    encoder_name: str, root: Path = DEFAULT_CACHE_ROOT
) -> dict[str, Any]:
    paths = cache_paths(root, encoder_name)
    if not cache_exists(root, encoder_name):
        raise FileNotFoundError(
            f"no cache for {encoder_name!r}; run `wav2taste cache --encoder {encoder_name}` first",
        )
    return {
        "embeddings": torch.load(paths["embeddings"], weights_only=False),
        "targets": torch.load(paths["targets"], weights_only=False),
        "masks": torch.load(paths["masks"], weights_only=False),
        "split_index": json.loads(paths["split_index"].read_text()),
        "meta": json.loads(paths["meta"].read_text()),
    }


def load_layered_cache(
    encoder_name: str, root: Path = DEFAULT_CACHE_ROOT
) -> dict[str, Any]:
    """Load a layered cache; same shape as load_cache but with embeddings_layered."""
    paths = cache_paths(root, encoder_name)
    if not layered_cache_exists(root, encoder_name):
        raise FileNotFoundError(
            f"no layered cache for {encoder_name!r}; "
            f"run `wav2taste cache --encoder {encoder_name} --layered` first.",
        )
    return {
        "embeddings": torch.load(paths["embeddings"], weights_only=False),
        "embeddings_layered": torch.load(paths["embeddings_layered"], weights_only=False),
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
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers that decode audio ahead of the GPU.")
    p.add_argument("--amp", action="store_true",
                   help="bf16 autocast for the encoder forward (faster; cached "
                        "embeddings then differ slightly from fp32).")
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--device", default=None)
    p.add_argument("--dataset-id", default=DATASET_ID)
    p.add_argument("--force", action="store_true", help="rebuild even if cache exists")
    p.add_argument("--layered", action="store_true",
                   help="also produce embeddings_layered.pt with per-layer embeddings "
                        "(transformer-based encoders only).")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    pooled_done = cache_exists(args.cache_root, args.encoder)
    layered_done = layered_cache_exists(args.cache_root, args.encoder)
    if pooled_done and (not args.layered or layered_done) and not args.force:
        print(f"cache already exists for {args.encoder!r}"
              f"{' (layered)' if args.layered else ''}; pass --force to rebuild")
        return

    build_cache(
        encoder_name=args.encoder,
        root=args.cache_root,
        batch_size=args.batch_size,
        max_seconds=args.max_seconds,
        device=args.device,
        dataset_id=args.dataset_id,
        layered=args.layered,
        num_workers=args.num_workers,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
