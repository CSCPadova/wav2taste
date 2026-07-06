#!/usr/bin/env python
"""Materialize a regular (pooled) embeddings cache by slicing a chosen layer
from an existing layered cache.

Reads ``<cache-root>/<source-encoder>/embeddings_layered.pt`` (per-sample
tensor of shape ``(n_layers, D)``) and writes the requested layer as a
1-D embedding under ``<cache-root>/<target-name>/``. Copies the targets,
masks, and split index from the source so the resulting directory is a
drop-in cache that the existing fusion / probe pipelines consume without
needing the source encoder to be re-instantiated.

Used to feed layer-aware fusion (Chapter 6 best-layer follow-up) into
the existing :func:`wav2taste.study.run_fusion` code path:
build e.g. ``ast_l6`` once, then pass ``--encoders ast_l6 vggish mule``
to the fusion CLI exactly as if it were a registered encoder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from wav2taste.cache import (
    DEFAULT_CACHE_ROOT,
    cache_paths,
    layered_cache_exists,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-encoder", required=True,
                   help="name of an encoder with an existing layered cache (e.g. 'ast')")
    p.add_argument("--layer", type=int, required=True,
                   help="layer index to extract (0-indexed; for AST 0=patch embed, 12=final block)")
    p.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT,
                   help="root containing both the source and target cache dirs")
    p.add_argument("--target-name", required=True,
                   help="output cache name (e.g. 'ast_l6'); written under <cache-root>/<target-name>/")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing target cache")
    args = p.parse_args()

    if not layered_cache_exists(args.cache_root, args.source_encoder):
        sys.exit(
            f"no layered cache for {args.source_encoder!r} at "
            f"{args.cache_root}/{args.source_encoder}/embeddings_layered.pt; "
            "build it first with `wav2taste cache --encoder ... --layered`",
        )

    src = cache_paths(args.cache_root, args.source_encoder)
    dst = cache_paths(args.cache_root, args.target_name)
    if dst["embeddings"].exists() and not args.force:
        sys.exit(f"target cache already exists at {dst['embeddings'].parent}; pass --force to overwrite")
    dst["embeddings"].parent.mkdir(parents=True, exist_ok=True)

    src_meta = json.loads(src["meta"].read_text())
    n_layers = int(src_meta.get("n_layers", 0))
    if not 0 <= args.layer < n_layers:
        sys.exit(f"layer {args.layer} out of bounds; source has n_layers={n_layers}")

    layered = torch.load(src["embeddings_layered"], weights_only=False)
    sliced: dict[str, torch.Tensor] = {}
    for sid, tensor in layered.items():
        if tensor.ndim != 2:
            sys.exit(f"unexpected layered tensor shape {tensor.shape} for sample {sid!r}")
        sliced[sid] = tensor[args.layer].clone()

    torch.save(sliced, dst["embeddings"])
    shutil.copyfile(src["targets"], dst["targets"])
    shutil.copyfile(src["masks"], dst["masks"])
    shutil.copyfile(src["split_index"], dst["split_index"])

    embedding_dim = int(next(iter(sliced.values())).shape[0])
    out_meta = dict(src_meta)
    out_meta.update({
        "encoder": args.target_name,
        "derived_from": args.source_encoder,
        "layer": int(args.layer),
        "embedding_dim": embedding_dim,
        "created_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    })
    out_meta.pop("n_layers", None)
    dst["meta"].write_text(json.dumps(out_meta, indent=2))

    print(f"wrote {len(sliced)} items to {dst['embeddings'].parent}")
    print(f"  shape per sample: ({embedding_dim},)")
    print(f"  derived_from: {args.source_encoder}, layer: {args.layer}")


if __name__ == "__main__":
    main()
