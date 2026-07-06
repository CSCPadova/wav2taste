"""Apply a trained fusion (or single-encoder) head to MTG-Jamendo embeddings.

Reads one or more per-encoder caches built by
``wav2taste jamendo-cache --encoder <name>`` (MULE included, via the
torch-native port), intersects chunk-ids across encoders, runs the head,
and writes two parquet files:

  <output_dir>/jamendo_predictions_chunks.parquet
      one row per 15-second chunk: track_id, chunk_id, sub_idx, sub_start,
      sub_end, duration_seconds, track_path, sweet, bitter, salty, sour, spicy

  <output_dir>/jamendo_predictions_tracks.parquet
      one row per track: track_id, track_path, duration_seconds, n_chunks,
      sweet, bitter, salty, sour, spicy  (mean across the track's chunks)

Single-encoder checkpoints (cfg with ``encoder`` but no ``encoders``)
work too -- the loader detects them and instantiates a TasteRegressor
proxy head.

Usage::

    uv run python scripts/predict_jamendo.py \\
        --checkpoint /nfsd/.../runs/fusion_ast+vggish+mule/best.pt \\
        --cache-root /nfsd/.../cache \\
        --manifest-encoder ast \\
        --output-dir /nfsd/.../runs/fusion_ast+vggish+mule/jamendo \\
        --label fusion_triple_jamendo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from wav2taste.constants import TARGETS
from wav2taste.model import TasteRegressor
from wav2taste.study import GatedFusionRegressor


# =====================================================================
#   Cache loading
# =====================================================================


def _load_jamendo_cache(
    cache_root: Path, encoder: str,
) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    """Load one encoder's Jamendo embedding cache and its per-chunk manifest.

    Returns (embeddings, manifest_by_chunk_id).
    """
    base = cache_root / "jamendo" / encoder
    if not base.exists():
        raise FileNotFoundError(f"missing Jamendo cache for encoder={encoder} at {base}")
    embeddings = torch.load(base / "embeddings.pt", weights_only=False)
    manifest_doc = json.loads((base / "manifest.json").read_text())
    manifest_by_id = {entry["chunk_id"]: entry for entry in manifest_doc["records"]}
    return embeddings, manifest_by_id


# =====================================================================
#   Dataset / collate
# =====================================================================


class _JamendoMultiDataset(Dataset):
    def __init__(
        self,
        embeddings_by_enc: dict[str, dict[str, torch.Tensor]],
        ids: list[str],
    ) -> None:
        self.ids = ids
        self.embeddings_by_enc = embeddings_by_enc

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, object]:
        sid = self.ids[idx]
        return {
            "id": sid,
            "embeddings": {
                name: emb[sid] for name, emb in self.embeddings_by_enc.items()
            },
        }


def _multi_collate(batch: list[dict[str, object]]) -> dict[str, object]:
    names = list(batch[0]["embeddings"])
    return {
        "id": [item["id"] for item in batch],
        "embeddings": {
            name: torch.stack([item["embeddings"][name] for item in batch])
            for name in names
        },
    }


# =====================================================================
#   Main
# =====================================================================


def main() -> None:
    p = argparse.ArgumentParser(
        description="Predict 5 taste ratings on MTG-Jamendo from cached embeddings.",
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument(
        "--manifest-encoder", default=None,
        help="Which encoder's manifest.json to use for per-chunk metadata "
             "(track_id/sub_start/...). Defaults to the first encoder in "
             "the checkpoint config.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-items", type=int, default=None,
                   help="Random subsample at most this many chunk-ids (debug).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    target_names = tuple(cfg.get("target_names", TARGETS))

    encoders: list[str] = cfg.get("encoders") or [cfg["encoder"]]
    print(f"# checkpoint expects encoders: {encoders}, targets: {target_names}")

    embeddings_by_enc: dict[str, dict[str, torch.Tensor]] = {}
    manifest_by_id: dict[str, dict] = {}
    manifest_source = args.manifest_encoder or encoders[0]
    for enc in encoders:
        emb, mani = _load_jamendo_cache(args.cache_root, enc)
        embeddings_by_enc[enc] = emb
        if enc == manifest_source:
            manifest_by_id = mani
    if not manifest_by_id:
        # The requested manifest encoder isn't part of the fusion; load it explicitly.
        _, manifest_by_id = _load_jamendo_cache(args.cache_root, manifest_source)

    common = set(embeddings_by_enc[encoders[0]])
    for enc in encoders[1:]:
        common &= set(embeddings_by_enc[enc])
    # Restrict to ids that also have manifest metadata (should match exactly,
    # but guard against shard-merge skew).
    common &= set(manifest_by_id)
    ordered_ids = sorted(common)
    print(f"# common chunk-ids across encoders & manifest: {len(ordered_ids)}")

    if args.max_items is not None and args.max_items < len(ordered_ids):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(ordered_ids), size=args.max_items, replace=False)
        ordered_ids = [ordered_ids[i] for i in sorted(idx.tolist())]
        print(f"# subsampled to {len(ordered_ids)} chunks")

    if not ordered_ids:
        raise SystemExit("no chunks to predict on -- check cache paths / encoders.")

    input_dims = {
        enc: embeddings_by_enc[enc][ordered_ids[0]].shape[-1] for enc in encoders
    }
    if len(encoders) > 1:
        model: nn.Module = GatedFusionRegressor(
            input_dims=input_dims,
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            n_outputs=len(target_names),
        )
    else:
        # Single-encoder TasteRegressor: synthesise a proxy encoder so the
        # head's first Linear gets the right input dimension.
        class _Proxy(nn.Module):
            embedding_dim = input_dims[encoders[0]]
            sample_rate = 0
            def freeze(self) -> None: ...
        model = TasteRegressor(
            encoder=_Proxy(),
            hidden=cfg["hidden"],
            dropout=cfg["dropout"],
            n_outputs=len(target_names),
            freeze_encoder=True,
        )
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()

    ds = _JamendoMultiDataset(embeddings_by_enc, ordered_ids)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, collate_fn=_multi_collate,
    )

    preds_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            embs = {name: t.to(device) for name, t in batch["embeddings"].items()}
            if len(encoders) > 1:
                out = model(embs)
            else:
                out = model.forward_from_embedding(embs[encoders[0]])
            preds_chunks.append(out.cpu().numpy())
    P = np.concatenate(preds_chunks, axis=0).astype(np.float32)

    # ---------- per-chunk parquet ----------
    chunk_rows = []
    for chunk_id, pred in zip(ordered_ids, P):
        meta = manifest_by_id[chunk_id]
        row = {
            "chunk_id": chunk_id,
            "track_id": meta["track_id"],
            "track_path": meta["track_path"],
            "sub_idx": int(meta["sub_idx"]),
            "sub_start": float(meta["sub_start"]),
            "sub_end": float(meta["sub_end"]),
            "duration_seconds": float(meta["duration_seconds"]),
        }
        for i, tname in enumerate(target_names):
            row[tname] = float(pred[i])
        chunk_rows.append(row)
    chunks_df = pd.DataFrame(chunk_rows)

    # ---------- per-track parquet (mean across chunks) ----------
    grouped = chunks_df.groupby("track_id", sort=False)
    track_rows = []
    for track_id, sub in grouped:
        row = {
            "track_id": track_id,
            "track_path": sub["track_path"].iloc[0],
            "duration_seconds": float(sub["duration_seconds"].iloc[0]),
            "n_chunks": int(len(sub)),
        }
        for tname in target_names:
            row[tname] = float(sub[tname].mean())
        track_rows.append(row)
    tracks_df = pd.DataFrame(track_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = args.output_dir / "jamendo_predictions_chunks.parquet"
    tracks_path = args.output_dir / "jamendo_predictions_tracks.parquet"
    chunks_df.to_parquet(chunks_path, index=False)
    tracks_df.to_parquet(tracks_path, index=False)

    label = args.label or args.checkpoint.parent.name + "_jamendo"
    meta = {
        "label": label,
        "checkpoint": str(args.checkpoint),
        "encoders": encoders,
        "target_names": list(target_names),
        "n_chunks": int(len(chunks_df)),
        "n_tracks": int(len(tracks_df)),
        "max_items": args.max_items,
    }
    (args.output_dir / "jamendo_predictions_meta.json").write_text(
        json.dumps(meta, indent=2),
    )
    print(
        f"# wrote {chunks_path}: n={len(chunks_df)} chunks\n"
        f"# wrote {tracks_path}: n={len(tracks_df)} tracks\n"
        f"# label={label}",
    )


if __name__ == "__main__":
    main()
