"""Mass embedding extraction over an audio database via onnxruntime.

    wav2taste export --encoder clap --out clap.onnx
    wav2taste extract --model clap.onnx --input /data/songs \
        --glob "**/*.mp3" --out clap_embeddings.parquet --providers cuda,cpu

Designed for *large* corpora: it streams files, decodes/resamples on a host-side
worker pool, runs the ONNX graph (CUDA execution provider when available, CPU
fallback), mean-pools the fixed-length windows of each clip into one vector, and
writes results incrementally so a crash never loses completed work. ``--resume``
skips files already present in the output.

The encoder's sample rate, window length and embedding dim are read from the
``<model>.onnx.json`` sidecar written by ``wav2taste export``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from tqdm import tqdm

log = logging.getLogger(__name__)

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")


def _require(pkg: str):
    try:
        return __import__(pkg)
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            f"{pkg} is required for extraction; install with `uv sync --group onnx`.",
        ) from e


def load_manifest(model_path: Path) -> dict:
    sidecar = model_path.with_suffix(model_path.suffix + ".json")
    if not sidecar.exists():
        raise SystemExit(
            f"missing sidecar manifest {sidecar}; re-export with wav2taste export.",
        )
    return json.loads(sidecar.read_text())


def iter_worklist(
    input_path: Path, glob: str, id_column: str, path_column: str,
) -> list[tuple[str, Path]]:
    """Return ``[(id, path), ...]`` from a directory glob or a CSV manifest."""
    if input_path.is_dir():
        items: list[tuple[str, Path]] = []
        for p in sorted(input_path.glob(glob)):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                items.append((p.stem, p))
        return items
    # CSV manifest with id + path columns.
    items = []
    with input_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append((str(row[id_column]), Path(row[path_column])))
    return items


def decode_to_windows(path: Path, sample_rate: int, chunk_samples: int) -> np.ndarray:
    """Decode a file to mono @ sample_rate, return ``(n_windows, chunk_samples)``."""
    arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = torch.from_numpy(arr)
    if wav.ndim == 2:
        wav = wav.mean(dim=1)
    if sr != sample_rate:
        wav = AF.resample(wav, sr, sample_rate)
    T = wav.shape[0]
    if T < chunk_samples:
        wav = torch.nn.functional.pad(wav, (0, chunk_samples - T))
    else:
        n_win = -(-T // chunk_samples)  # ceil
        pad = n_win * chunk_samples - T
        if pad:
            wav = torch.nn.functional.pad(wav, (0, pad))
    windows = wav.reshape(-1, chunk_samples)
    return windows.numpy().astype(np.float32)


def _parquet_shards(out: Path) -> list[Path]:
    """The main output plus any ``<stem>.partN`` shards from resumed runs."""
    shards = [out] if out.exists() else []
    shards += sorted(out.parent.glob(f"{out.stem}.part*{out.suffix}"))
    return shards


def existing_ids(out: Path, fmt: str) -> set[str]:
    try:
        if fmt == "parquet":
            import pyarrow.parquet as pq
            ids: set[str] = set()
            for shard in _parquet_shards(out):
                ids.update(pq.read_table(str(shard), columns=["id"]).column("id").to_pylist())
            return ids
        if not out.exists():
            return set()
        data = np.load(out, allow_pickle=True)
        return set(data["ids"].tolist())
    except Exception as e:  # pragma: no cover
        log.warning("could not read existing ids from %s (%s); not resuming", out, e)
        return set()


def make_session(model_path: Path, providers: list[str]):
    ort = _require("onnxruntime")
    prov_map = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider",
                "tensorrt": "TensorrtExecutionProvider"}
    requested = [prov_map.get(p, p) for p in providers]
    available = set(ort.get_available_providers())
    chosen = [p for p in requested if p in available] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=chosen)
    log.info("onnxruntime providers: requested=%s -> using=%s", requested, sess.get_providers())
    return sess


def _run_batched(sess, windows: np.ndarray, batch_chunks: int, n_outputs: int) -> list[np.ndarray]:
    """Run windows through ORT in sub-batches; return mean-pooled outputs."""
    sums: list[np.ndarray | None] = [None] * n_outputs
    total = 0
    for start in range(0, windows.shape[0], batch_chunks):
        batch = windows[start : start + batch_chunks]
        outs = sess.run(None, {"waveform": batch})
        for i in range(n_outputs):
            s = outs[i].sum(axis=0)
            sums[i] = s if sums[i] is None else sums[i] + s
        total += batch.shape[0]
    return [s / max(total, 1) for s in sums]


def main() -> None:
    p = argparse.ArgumentParser(description="Extract embeddings over an audio DB via onnxruntime.")
    p.add_argument("--model", type=Path, required=True, help="exported .onnx model")
    p.add_argument("--input", type=Path, required=True, help="audio dir or CSV manifest")
    p.add_argument("--glob", default="**/*", help="glob when --input is a directory")
    p.add_argument("--id-column", default="id")
    p.add_argument("--path-column", default="path")
    p.add_argument("--out", type=Path, required=True, help="output .parquet or .npz")
    p.add_argument("--format", choices=("parquet", "npz"), default="parquet")
    p.add_argument("--batch-chunks", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--providers", default="cuda,cpu", help="comma list: cuda,cpu,tensorrt")
    p.add_argument("--resume", action="store_true", help="skip ids already in --out")
    p.add_argument("--on-error", choices=("skip", "fail"), default="skip")
    p.add_argument("--flush-every", type=int, default=256, help="parquet rows per write")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    manifest = load_manifest(args.model)
    sr = int(manifest["sample_rate"])
    chunk_samples = int(manifest["chunk_samples"])
    emit_taste = bool(manifest.get("emit_taste"))
    target_names = list(manifest.get("target_names", []))
    n_outputs = 2 if emit_taste else 1

    worklist = iter_worklist(args.input, args.glob, args.id_column, args.path_column)
    done = existing_ids(args.out, args.format) if args.resume else set()
    if done:
        worklist = [(i, pth) for (i, pth) in worklist if i not in done]
    log.info("files to process: %d (skipping %d already done)", len(worklist), len(done))
    if not worklist:
        return

    sess = make_session(args.model, args.providers.split(","))

    def decode(item: tuple[str, Path]):
        sid, path = item
        try:
            return sid, decode_to_windows(path, sr, chunk_samples), None
        except Exception as e:  # noqa: BLE001
            return sid, None, str(e)

    writer = _ResultWriter(args.out, args.format, emit_taste, target_names, args.flush_every)
    n_ok = n_err = 0
    try:
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            for sid, windows, err in tqdm(
                pool.map(decode, worklist), total=len(worklist), desc="extract",
            ):
                if err is not None or windows is None:
                    n_err += 1
                    log.warning("decode failed for %s: %s", sid, err)
                    if args.on_error == "fail":
                        raise SystemExit(f"decode failed for {sid}: {err}")
                    continue
                pooled = _run_batched(sess, windows, args.batch_chunks, n_outputs)
                emb = pooled[0].astype(np.float32)
                tastes = pooled[1].astype(np.float32) if emit_taste else None
                writer.add(sid, emb, tastes)
                n_ok += 1
    finally:
        writer.close()
    log.info("wrote %d embeddings to %s (%d failed)", n_ok, args.out, n_err)


class _ResultWriter:
    """Incremental parquet writer (or buffered npz) keyed by id."""

    def __init__(self, out: Path, fmt: str, emit_taste: bool,
                 target_names: list[str], flush_every: int) -> None:
        self.out = out
        self.fmt = fmt
        self.emit_taste = emit_taste
        self.target_names = target_names
        self.flush_every = flush_every
        out.parent.mkdir(parents=True, exist_ok=True)
        self._buf: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        self._pq_writer = None
        self._pa = None
        if fmt == "parquet":
            self._pa = _require("pyarrow")
            # ParquetWriter is created lazily on first batch (needs the schema).

    def add(self, sid: str, emb: np.ndarray, tastes: np.ndarray | None) -> None:
        self._buf.append((sid, emb, tastes))
        if self.fmt == "parquet" and len(self._buf) >= self.flush_every:
            self._flush_parquet()

    def _flush_parquet(self) -> None:
        if not self._buf:
            return
        pa = self._pa
        ids = [b[0] for b in self._buf]
        embs = [b[1].tolist() for b in self._buf]
        cols = {"id": pa.array(ids), "embedding": pa.array(embs)}
        if self.emit_taste:
            taste_mat = np.stack([b[2] for b in self._buf])
            for j, name in enumerate(self.target_names):
                cols[name] = pa.array(taste_mat[:, j].tolist())
        table = pa.table(cols)
        if self._pq_writer is None:
            import pyarrow.parquet as pq
            # ParquetWriter cannot append to an existing file, so a resumed run
            # (output already present) writes its new rows to a sibling shard.
            target = self.out
            if target.exists():
                k = 1
                while (cand := target.with_name(f"{target.stem}.part{k}{target.suffix}")).exists():
                    k += 1
                target = cand
                log.info("output exists; resumed rows go to shard %s", target)
            self._resolved_out = target
            self._pq_writer = pq.ParquetWriter(str(target), table.schema)
        self._pq_writer.write_table(table)
        self._buf.clear()

    def close(self) -> None:
        if self.fmt == "parquet":
            self._flush_parquet()
            if self._pq_writer is not None:
                self._pq_writer.close()
        else:
            ids = np.array([b[0] for b in self._buf])
            embs = np.stack([b[1] for b in self._buf]) if self._buf else np.empty((0, 0))
            payload = {"ids": ids, "embeddings": embs}
            if self.emit_taste and self._buf:
                payload["tastes"] = np.stack([b[2] for b in self._buf])
                payload["target_names"] = np.array(self.target_names)
            np.savez_compressed(self.out, **payload)


if __name__ == "__main__":
    main()
