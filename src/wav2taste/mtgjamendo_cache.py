"""Build per-encoder, per-15s-chunk embedding caches over MTG-Jamendo.

Mirrors :mod:`wav2taste.fma_cache` in spirit but without
ground-truth taste labels (MTG-Jamendo has none -- the regressor is the
labeller). Each chunk is a 15-second sub-clip of a Jamendo track.

Run as a CLI: ``wav2taste jamendo-cache --encoder <name> --shard 0/16 ...``.
Designed to run as a sharded array (one shard per worker); shards are
round-robin so each slice has balanced track-id coverage.

Output layout (under ``<cache_root>/jamendo/<encoder>/``):

    embeddings.pt       dict[chunk_id -> (D,) float32 tensor]
    manifest.json       per-chunk metadata (track_id, sub_start, ...)
    meta.json           encoder name, embedding dim, sample rate, ...
    track_index.json    track_id -> ordered list of chunk_ids
    shards/<idx>.pt     per-shard partial caches (merged into the
                         top-level files by --merge once all shards
                         finish)

Two-phase to support array jobs cleanly:

1. ``--shard i/N``: write per-shard partials under ``shards/`` only.
2. ``--merge``    : merge all completed shards into the canonical files.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wav2taste._prefetch import prefetch_ordered
from wav2taste.encoders import build_encoder, list_encoders
from wav2taste.mtgjamendo import (
    DEFAULT_CHUNK_SECONDS,
    JamendoChunkRecord,
    audio_path,
    build_chunk_records,
    load_jamendo_index,
    serialise_records,
    shard_records,
)

log = logging.getLogger(__name__)

# Wall-clock cap on a single ffmpeg decode. Valid tracks decode in well under a
# second; this only fires on a genuinely stuck process so one bad file cannot
# hang a whole 24h shard (it is reported as a failed chunk instead).
_DECODE_TIMEOUT_S = 300


# =====================================================================
#   Audio decoding (matches fma_cache: direct ffmpeg subprocess, no
#   librosa/torchcodec to avoid the FD/memory-pinning failure modes that
#   broke the cluster runs there).
# =====================================================================


def _ffmpeg_decode_full(path: Path, *, target_sr: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(path),
        "-ac", "1",
        "-ar", str(int(target_sr)),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, check=False, timeout=_DECODE_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"ffmpeg failed on {path}: "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}",
        )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _slice_with_padding(
    arr: np.ndarray,
    *,
    start: float,
    end: float,
    sr: int,
) -> np.ndarray:
    """Slice ``arr`` to ``[start, end)`` seconds, padding with zeros if short.

    Always returns a freshly allocated, owning, writable array so that
    every in-flight sub-chunk does NOT pin the parent ffmpeg stdout
    buffer (the FMA OOM bug fix).
    """
    expected = int(round((end - start) * sr))
    s = int(round(start * sr))
    e = s + expected
    sub = arr[s:e]
    if sub.size < expected:
        sub = np.pad(sub, (0, expected - sub.size))
    out = np.empty(expected, dtype=np.float32)
    out[:] = sub
    return out


def _load_track_with_subs(
    track_records: list[JamendoChunkRecord],
    audio_root: Path,
    *,
    target_sr: int,
) -> list[tuple[JamendoChunkRecord, torch.Tensor]]:
    """Decode the parent track once, slice it for every sub-chunk record.

    All records must share the same ``track_path``. Caller is responsible
    for accounting failures (FileNotFoundError / ValueError are raised).
    """
    if not track_records:
        return []
    path = audio_path(audio_root, track_records[0])
    if not path.exists():
        raise FileNotFoundError(path)
    parent_view = _ffmpeg_decode_full(path, target_sr=target_sr)
    if parent_view.size == 0:
        raise ValueError(f"empty parent decode for {path}")
    parent_audio = np.array(parent_view, dtype=np.float32, copy=True)
    del parent_view

    out: list[tuple[JamendoChunkRecord, torch.Tensor]] = []
    for record in track_records:
        sliced = _slice_with_padding(
            parent_audio,
            start=record.sub_start,
            end=record.sub_end,
            sr=target_sr,
        )
        out.append((record, torch.from_numpy(sliced)))
    return out


# =====================================================================
#   Cache layout helpers
# =====================================================================


def cache_dir(cache_root: Path, encoder_name: str) -> Path:
    return cache_root / "jamendo" / encoder_name


def shard_dir(cache_root: Path, encoder_name: str) -> Path:
    return cache_dir(cache_root, encoder_name) / "shards"


def shard_path(cache_root: Path, encoder_name: str, shard_idx: int) -> Path:
    return shard_dir(cache_root, encoder_name) / f"{shard_idx:04d}.pt"


# =====================================================================
#   Shard build
# =====================================================================


def build_shard(
    *,
    encoder_name: str,
    metadata_dir: Path,
    audio_root: Path,
    cache_root: Path,
    shard_idx: int,
    shard_count: int,
    chunk_seconds: float,
    batch_size: int,
    device: str,
    skip_existing: bool = True,
    decode_workers: int = 8,
    prefetch: int | None = None,
    amp: bool = False,
) -> Path:
    """Run encoder forward over the records in shard ``shard_idx`` and
    write the partial cache to ``shards/<idx>.pt``.

    ``decode_workers`` ffmpeg decodes run a bounded window ahead of the GPU so
    decoding overlaps inference; ``amp`` enables bf16 autocast for the encoder
    forward (faster, but the cached embeddings then differ slightly from fp32).
    """
    out_path = shard_path(cache_root, encoder_name, shard_idx)
    if skip_existing and out_path.exists():
        log.info("shard %d already exists at %s; skipping", shard_idx, out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tracks = load_jamendo_index(metadata_dir)
    log.info("loaded %d tracks from %s", len(tracks), metadata_dir)
    records = build_chunk_records(tracks, chunk_seconds=chunk_seconds)
    shard = shard_records(records, shard_idx=shard_idx, shard_count=shard_count)
    log.info(
        "encoder=%s shard=%d/%d records=%d (of %d total)",
        encoder_name, shard_idx, shard_count, len(shard), len(records),
    )

    encoder = build_encoder(encoder_name).to(device)
    encoder.freeze()
    target_sr = encoder.sample_rate

    embeddings: dict[str, torch.Tensor] = {}
    failed: list[dict[str, Any]] = []

    batch_records: list[JamendoChunkRecord] = []
    batch_audio: list[torch.Tensor] = []

    use_amp = amp and str(device).startswith("cuda")

    def flush() -> None:
        if not batch_records:
            return
        max_len = max(a.shape[0] for a in batch_audio)
        padded = torch.zeros(len(batch_audio), max_len, dtype=torch.float32)
        for i, a in enumerate(batch_audio):
            padded[i, : a.shape[0]] = a
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if use_amp else contextlib.nullcontext()
        )
        with torch.no_grad(), autocast:
            emb = encoder.embed(padded.to(device)).float().cpu()
        for r, e in zip(batch_records, emb):
            embeddings[r.chunk_id] = e.contiguous()
        batch_records.clear()
        batch_audio.clear()

    # Group records by parent track so we decode each file exactly once.
    by_track: dict[str, list[JamendoChunkRecord]] = {}
    track_order: list[str] = []
    for record in shard:
        bucket = by_track.setdefault(record.track_path, [])
        if not bucket:
            track_order.append(record.track_path)
        bucket.append(record)

    # Decode tracks in a thread pool a bounded window ahead of the GPU so the
    # ffmpeg decode of the next tracks overlaps this batch's inference.
    def _decode(track_path: str):
        return _load_track_with_subs(
            by_track[track_path], audio_root, target_sr=target_sr,
        )

    for parent_idx, (track_path, decoded, exc) in enumerate(prefetch_ordered(
        track_order, _decode,
        workers=decode_workers, prefetch=prefetch,
        expected=(FileNotFoundError, ValueError, subprocess.TimeoutExpired),
    )):
        if exc is not None:
            for r in by_track[track_path]:
                failed.append({"chunk_id": r.chunk_id, "reason": str(exc)})
            del by_track[track_path]  # free this track's records eagerly
            continue
        for record, audio in decoded:
            batch_records.append(record)
            batch_audio.append(audio)
            if len(batch_records) >= batch_size:
                flush()
        del decoded
        del by_track[track_path]  # free this track's records eagerly
        if (parent_idx + 1) % 256 == 0:
            gc.collect()
            if (parent_idx + 1) % 4096 == 0:
                log.info(
                    "encoder=%s shard=%d/%d tracks=%d/%d encoded=%d failed=%d",
                    encoder_name, shard_idx, shard_count,
                    parent_idx + 1, len(track_order),
                    len(embeddings), len(failed),
                )
    flush()

    payload = {
        "encoder": encoder_name,
        "shard_idx": int(shard_idx),
        "shard_count": int(shard_count),
        "embeddings": embeddings,
        "failed": failed,
        "n_processed": len(embeddings),
        "n_total": len(shard),
        "manifest": serialise_records([r for r in shard if r.chunk_id in embeddings]),
        "embedding_dim": int(encoder.embedding_dim),
        "sample_rate": int(encoder.sample_rate),
        "chunk_seconds": float(chunk_seconds),
    }
    torch.save(payload, out_path)
    log.info(
        "shard %d done: %d/%d encoded, %d failed -> %s",
        shard_idx, len(embeddings), len(shard), len(failed), out_path,
    )
    return out_path


# =====================================================================
#   Merge
# =====================================================================


def merge_shards(
    *,
    encoder_name: str,
    cache_root: Path,
    chunk_seconds: float,
) -> None:
    """Combine all completed shards into the canonical cache files."""
    sd = shard_dir(cache_root, encoder_name)
    if not sd.exists():
        raise FileNotFoundError(f"no shards directory at {sd}")
    shard_files = sorted(sd.glob("*.pt"))
    if not shard_files:
        raise RuntimeError(f"no shard .pt files in {sd}")

    embeddings: dict[str, torch.Tensor] = {}
    manifest: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    embedding_dim = None
    sample_rate = None

    for path in shard_files:
        payload = torch.load(path, weights_only=False)
        embeddings.update(payload["embeddings"])
        manifest.extend(payload["manifest"])
        failed.extend(payload["failed"])
        embedding_dim = embedding_dim or payload["embedding_dim"]
        sample_rate = sample_rate or payload["sample_rate"]

    out_dir = cache_dir(cache_root, encoder_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, out_dir / "embeddings.pt")

    # Reconstruct track_index: track_id -> ordered chunk_ids by sub_idx.
    by_track: dict[str, list[tuple[int, str]]] = {}
    for entry in manifest:
        by_track.setdefault(str(entry["track_id"]), []).append(
            (int(entry["sub_idx"]), str(entry["chunk_id"])),
        )
    track_index: dict[str, list[str]] = {}
    for track_id, items in by_track.items():
        items.sort()
        track_index[track_id] = [chunk_id for _, chunk_id in items]

    (out_dir / "manifest.json").write_text(
        json.dumps({"n_records": len(manifest), "records": manifest}, indent=2),
    )
    (out_dir / "track_index.json").write_text(json.dumps(track_index, indent=2))
    (out_dir / "meta.json").write_text(json.dumps({
        "encoder": encoder_name,
        "embedding_dim": int(embedding_dim) if embedding_dim is not None else None,
        "sample_rate": int(sample_rate) if sample_rate is not None else None,
        "chunk_seconds": float(chunk_seconds),
        "n_records": len(embeddings),
        "n_failed": len(failed),
        "n_tracks": len(track_index),
        "n_shards": len(shard_files),
        "merged_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    if failed:
        (out_dir / "failed.json").write_text(
            json.dumps({"n_failed": len(failed), "records": failed}, indent=2),
        )
    log.info(
        "merged %d shards into %s: %d records across %d tracks (%d failed)",
        len(shard_files), out_dir, len(embeddings), len(track_index), len(failed),
    )


# =====================================================================
#   CLI
# =====================================================================


def _parse_shard(spec: str) -> tuple[int, int]:
    if "/" not in spec:
        raise argparse.ArgumentTypeError(f"shard must be 'i/N', got {spec!r}")
    a, b = spec.split("/")
    return int(a), int(b)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build per-15s-chunk embedding cache for MTG-Jamendo.",
    )
    parser.add_argument(
        "--encoder", required=True, choices=list_encoders(),
        help="Encoder name (must be registered).",
    )
    parser.add_argument(
        "--metadata-dir", type=Path,
        default=Path("/nfsd/voce/machine_learning/datasets/mtg-jamendo-dataset/data"),
        help="MTG-Jamendo metadata directory containing autotagging.tsv.",
    )
    parser.add_argument(
        "--audio-root", type=Path,
        default=Path("/nfsd/voce/machine_learning/datasets/mtg-jamendo-dataset/dataset"),
        help="MTG-Jamendo audio root (contains the HH/<track>.mp3 subdirs).",
    )
    parser.add_argument(
        "--cache-root", type=Path, required=True,
        help="Where to write the cache (creates jamendo/<encoder>/ underneath).",
    )
    parser.add_argument(
        "--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS,
    )
    parser.add_argument("--shard", type=_parse_shard,
                        help="i/N shard spec for array jobs.")
    parser.add_argument("--merge", action="store_true",
                        help="Merge all completed shards into the canonical files.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--decode-workers", type=int, default=8,
                        help="ffmpeg decode threads run ahead of the GPU (0 = serial).")
    parser.add_argument("--prefetch", type=int, default=None,
                        help="max tracks decoded ahead of the GPU (default ~2x workers).")
    parser.add_argument("--amp", action="store_true",
                        help="bf16 autocast for the encoder forward (faster; cached "
                             "embeddings then differ slightly from fp32).")
    parser.add_argument("--device", default=None,
                        help="cuda / cpu (default: cuda if available)")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.merge:
        merge_shards(
            encoder_name=args.encoder,
            cache_root=args.cache_root,
            chunk_seconds=args.chunk_seconds,
        )
        return

    if args.shard is None:
        raise SystemExit("--shard or --merge is required")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    shard_idx, shard_count = args.shard
    build_shard(
        encoder_name=args.encoder,
        metadata_dir=args.metadata_dir,
        audio_root=args.audio_root,
        cache_root=args.cache_root,
        shard_idx=shard_idx,
        shard_count=shard_count,
        chunk_seconds=args.chunk_seconds,
        batch_size=args.batch_size,
        device=device,
        skip_existing=args.skip_existing,
        decode_workers=args.decode_workers,
        prefetch=args.prefetch,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
