"""Build per-encoder, per-15s-sub-chunk embedding caches over FMA.

Run as a CLI: ``wav2taste fma-cache --encoder <name> --shard 0/16 ...``.
Designed to run as a sharded array (one shard per worker); shards are
round-robin so each slice has balanced track-id coverage.

Output layout, mirroring the existing ``cache/`` convention:

    <cache_root>/fma/<encoder>/
        embeddings.pt       dict[chunk_id -> (D,) float32 tensor]
        targets.pt          dict[chunk_id -> (5,) float32 tensor]
        masks.pt            dict[chunk_id -> (5,) float32 tensor]
        genres.pt           dict[chunk_id -> int top-level genre id]
        echonest.pt         dict[chunk_id -> (8,) float32 tensor]
        manifest.json       per-chunk metadata
        meta.json           encoder name, embedding dim, sample rate, ...
        track_index.json    track_id -> ordered list of chunk_ids (for
                             reconstructing temporal sequences)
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
from wav2taste.fma import (
    DEFAULT_CHUNK_SECONDS,
    FMAChunkRecord,
    chunk_path,
    load_all_fma,
    serialise_records,
    shard_records,
)

log = logging.getLogger(__name__)


# =====================================================================
#   Audio loading
# =====================================================================


# Wall-clock cap on a single ffmpeg decode; only fires on a genuinely stuck
# process so one bad file cannot hang a whole shard (reported as a failed chunk).
_DECODE_TIMEOUT_S = 300


def _ffmpeg_decode_chunk(
    path: Path,
    *,
    offset: float,
    duration: float,
    target_sr: int,
) -> np.ndarray:
    """Decode a window of an audio file via the ``ffmpeg`` binary.

    Uses ``-ss <offset> -t <duration>`` placed BEFORE ``-i`` so ffmpeg
    seeks to the offset rather than decoding from the start. Outputs raw
    float32 little-endian PCM mono at ``target_sr`` to stdout. Subprocess
    is fully consumed and closed before this function returns, so no file
    descriptors or buffers leak across calls (the failure mode that broke
    the librosa / audioread path).
    """
    import subprocess

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel", "error",
        "-ss", f"{offset:.6f}",
        "-t", f"{duration:.6f}",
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
            f"ffmpeg failed on {path} (offset={offset} duration={duration}): "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}",
        )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _ffmpeg_decode_full(path: Path, *, target_sr: int) -> np.ndarray:
    """Decode an entire audio file via ffmpeg to mono float32 at target_sr."""
    import subprocess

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

    Always returns a freshly allocated, owning, C-contiguous, writable
    array. Critical for ``_load_parent_with_subs``, which feeds these
    arrays into ``torch.from_numpy``: if the result aliased the parent
    array (which itself aliased the subprocess stdout buffer), every
    in-flight sub-chunk would keep the previous ffmpeg process's stdout
    bytes pinned in memory and the cache build would OOM.
    """
    expected = int(round((end - start) * sr))
    s = int(round(start * sr))
    e = s + expected
    sub = arr[s:e]
    if sub.size < expected:
        sub = np.pad(sub, (0, expected - sub.size))
    out = np.empty(expected, dtype=np.float32)
    out[:] = sub  # forces a copy regardless of input aliasing / writability
    return out


def _load_chunk_audio(
    record: FMAChunkRecord,
    fma_root: Path,
    *,
    target_sr: int,
) -> torch.Tensor:
    """Load the 15-second sub-chunk waveform for ``record`` at ``target_sr``.

    Single-record entry point. The shard builder now batches consecutive
    sub-chunks of the same parent file via :func:`_load_parent_with_subs`
    so that ``ffmpeg`` is only invoked once per parent file. This entry
    point exists for one-off use and falls back to a direct ffmpeg
    subprocess seek/slice (no librosa, no audioread, no torchcodec --
    those leaked memory across calls and OOM'd on the cluster).
    """
    path = chunk_path(fma_root, record)
    if not path.exists():
        raise FileNotFoundError(path)
    duration = record.sub_end - record.sub_start
    arr = _ffmpeg_decode_chunk(
        path,
        offset=record.sub_start,
        duration=duration,
        target_sr=target_sr,
    )
    expected_samples = int(round(duration * target_sr))
    if arr.size == 0:
        raise ValueError(
            f"empty sub-chunk for {record.chunk_id} (offset={record.sub_start}, "
            f"duration={duration})",
        )
    if arr.size < expected_samples:
        arr = np.pad(arr, (0, expected_samples - arr.size))
    elif arr.size > expected_samples:
        arr = arr[:expected_samples]
    return torch.from_numpy(arr.astype(np.float32, copy=False))


def _load_parent_with_subs(
    parent_records: list[FMAChunkRecord],
    fma_root: Path,
    *,
    target_sr: int,
) -> list[tuple[FMAChunkRecord, torch.Tensor]]:
    """Decode the parent file once, slice it for every sub-chunk record.

    All records in ``parent_records`` must share the same
    ``parent_chunk_filename``. Returns ``(record, audio_tensor)`` pairs in
    input order. Empties / failures are skipped (caller is responsible for
    accounting).
    """
    if not parent_records:
        return []
    path = chunk_path(fma_root, parent_records[0])
    if not path.exists():
        raise FileNotFoundError(path)
    parent_view = _ffmpeg_decode_full(path, target_sr=target_sr)
    if parent_view.size == 0:
        raise ValueError(f"empty parent decode for {path}")

    # Critical: copy out of the np.frombuffer view immediately so that
    # subprocess.run's stdout bytes (~2-3 MB per parent) become eligible
    # for garbage collection. If we slice the view directly into torch
    # tensors, every in-flight sub-chunk pins its parent's stdout bytes
    # and the build OOMs after a few thousand parents.
    parent_audio = np.array(parent_view, dtype=np.float32, copy=True)
    del parent_view

    out: list[tuple[FMAChunkRecord, torch.Tensor]] = []
    for record in parent_records:
        sliced = _slice_with_padding(
            parent_audio,
            start=record.sub_start,
            end=record.sub_end,
            sr=target_sr,
        )
        out.append((record, torch.from_numpy(sliced)))
    return out


# =====================================================================
#   Cache writers
# =====================================================================


def shard_dir(cache_root: Path, encoder_name: str) -> Path:
    return cache_root / "fma" / encoder_name / "shards"


def shard_path(cache_root: Path, encoder_name: str, shard_idx: int) -> Path:
    return shard_dir(cache_root, encoder_name) / f"{shard_idx:04d}.pt"


def cache_dir(cache_root: Path, encoder_name: str) -> Path:
    return cache_root / "fma" / encoder_name


def _write_meta(cache_root: Path, encoder_name: str, encoder, *, n_records: int,
                chunk_seconds: float) -> None:
    meta = {
        "encoder": encoder_name,
        "embedding_dim": int(encoder.embedding_dim),
        "sample_rate": int(encoder.sample_rate),
        "chunk_seconds": float(chunk_seconds),
        "n_records_total": int(n_records),
        "created_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    }
    (cache_dir(cache_root, encoder_name) / "meta.json").write_text(
        json.dumps(meta, indent=2),
    )


# =====================================================================
#   Shard build
# =====================================================================


def build_shard(
    *,
    encoder_name: str,
    fma_root: Path,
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

    Round-robin sharding keeps each shard balanced over track ids.
    ``decode_workers`` ffmpeg decodes run a bounded window ahead of the GPU so
    decoding overlaps inference; ``amp`` enables bf16 autocast for the encoder
    forward (faster, but the cached embeddings then differ slightly from fp32).
    """
    out_path = shard_path(cache_root, encoder_name, shard_idx)
    if skip_existing and out_path.exists():
        log.info("shard %d already exists at %s; skipping", shard_idx, out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_all_fma(fma_root, chunk_seconds=chunk_seconds)
    shard = shard_records(records, shard_idx=shard_idx, shard_count=shard_count)
    log.info(
        "encoder=%s shard=%d/%d records=%d (of %d total)",
        encoder_name, shard_idx, shard_count, len(shard), len(records),
    )

    encoder = build_encoder(encoder_name).to(device)
    encoder.freeze()
    target_sr = encoder.sample_rate

    embeddings: dict[str, torch.Tensor] = {}
    targets: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    genres: dict[str, str] = {}
    echonest: dict[str, torch.Tensor] = {}
    failed: list[dict[str, Any]] = []

    batch_records: list[FMAChunkRecord] = []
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
            targets[r.chunk_id] = torch.from_numpy(r.targets).float()
            masks[r.chunk_id] = torch.from_numpy(r.mask).float()
            genres[r.chunk_id] = str(r.genre_top_level)
            echonest[r.chunk_id] = torch.from_numpy(r.echonest).float()
        batch_records.clear()
        batch_audio.clear()

    # Group consecutive shard records by parent_chunk_filename so that each
    # parent file is decoded by ffmpeg exactly once. Records inside a shard
    # are not guaranteed to be contiguous-by-parent, so explicitly bucket them.
    by_parent: dict[str, list[FMAChunkRecord]] = {}
    parent_order: list[str] = []
    for record in shard:
        bucket = by_parent.setdefault(record.parent_chunk_filename, [])
        if not bucket:
            parent_order.append(record.parent_chunk_filename)
        bucket.append(record)

    import gc

    # Decode parents in a thread pool a bounded window ahead of the GPU so the
    # ffmpeg decode of the next parents overlaps this batch's inference.
    def _decode(parent_name: str):
        return _load_parent_with_subs(
            by_parent[parent_name], fma_root, target_sr=target_sr,
        )

    for parent_idx, (parent_name, decoded, exc) in enumerate(prefetch_ordered(
        parent_order, _decode,
        workers=decode_workers, prefetch=prefetch,
        expected=(FileNotFoundError, ValueError, subprocess.TimeoutExpired),
    )):
        if exc is not None:
            for r in by_parent[parent_name]:
                failed.append({"chunk_id": r.chunk_id, "reason": str(exc)})
            del by_parent[parent_name]  # free this parent's records eagerly
            continue
        for record, audio in decoded:
            batch_records.append(record)
            batch_audio.append(audio)
            if len(batch_records) >= batch_size:
                flush()
        # Aggressively drop references and force gc periodically. Defensive
        # against numpy/torch arena-allocator slack accumulating in this
        # tight encode loop (~25k--50k parents per shard).
        del decoded
        del by_parent[parent_name]  # free this parent's records eagerly
        if (parent_idx + 1) % 256 == 0:
            gc.collect()
            if (parent_idx + 1) % 4096 == 0:
                log.info(
                    "encoder=%s shard=%d/%d parents=%d/%d encoded=%d failed=%d",
                    encoder_name, shard_idx, shard_count,
                    parent_idx + 1, len(parent_order),
                    len(embeddings), len(failed),
                )
    flush()

    payload = {
        "encoder": encoder_name,
        "shard_idx": int(shard_idx),
        "shard_count": int(shard_count),
        "embeddings": embeddings,
        "targets": targets,
        "masks": masks,
        "genres": genres,
        "echonest": echonest,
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
    fma_root: Path,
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
    targets: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    genres: dict[str, str] = {}
    echonest: dict[str, torch.Tensor] = {}
    manifest: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    embedding_dim = None
    sample_rate = None

    for path in shard_files:
        payload = torch.load(path, weights_only=False)
        embeddings.update(payload["embeddings"])
        targets.update(payload["targets"])
        masks.update(payload["masks"])
        genres.update(payload["genres"])
        echonest.update(payload["echonest"])
        manifest.extend(payload["manifest"])
        failed.extend(payload["failed"])
        embedding_dim = embedding_dim or payload["embedding_dim"]
        sample_rate = sample_rate or payload["sample_rate"]

    out_dir = cache_dir(cache_root, encoder_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, out_dir / "embeddings.pt")
    torch.save(targets, out_dir / "targets.pt")
    torch.save(masks, out_dir / "masks.pt")
    torch.save(genres, out_dir / "genres.pt")
    torch.save(echonest, out_dir / "echonest.pt")

    # Reconstruct track_index: track_id -> ordered chunk_ids by sub_start.
    by_track: dict[int, list[tuple[float, int, str]]] = {}
    for entry in manifest:
        key = (
            entry["parent_start"],
            entry["sub_idx"],
            entry["chunk_id"],
        )
        by_track.setdefault(int(entry["track_id"]), []).append(key)
    track_index: dict[str, list[str]] = {}
    for track_id, items in by_track.items():
        items.sort()
        track_index[str(track_id)] = [chunk_id for _, _, chunk_id in items]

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
    log.info(
        "merged %d shards into %s: %d records across %d tracks (%d failed)",
        len(shard_files), out_dir, len(embeddings), len(track_index), len(failed),
    )


# =====================================================================
#   CLI
# =====================================================================


def _parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``"i/N"`` shard spec."""
    if "/" not in spec:
        raise argparse.ArgumentTypeError(f"shard must be 'i/N', got {spec!r}")
    a, b = spec.split("/")
    return int(a), int(b)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build per-15s-sub-chunk embedding cache for FMA.",
    )
    parser.add_argument(
        "--encoder", required=True, choices=list_encoders(),
        help="Which encoder to cache.",
    )
    parser.add_argument(
        "--fma-root", type=Path,
        default=Path("/nfsd/voce/machine_learning/datasets/fma_ins"),
        help="FMA dataset root with meta/ and output/ subfolders.",
    )
    parser.add_argument(
        "--cache-root", type=Path, required=True,
        help="Where to write the cache (creates fma/<encoder>/ underneath).",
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
                        help="max parents decoded ahead of the GPU (default ~2x workers).")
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
            fma_root=args.fma_root,
            chunk_seconds=args.chunk_seconds,
        )
        return

    if args.shard is None:
        raise SystemExit("--shard or --merge is required")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    shard_idx, shard_count = args.shard
    build_shard(
        encoder_name=args.encoder,
        fma_root=args.fma_root,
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
