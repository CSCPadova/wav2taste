"""FMA-extended dataset loading.

Reads the three sources of metadata produced by the music-flavor-analysis
preprocessing pipeline (see ``../../music-flavor-analysis/notebooks/01-...``):

- ``flavors.csv``        track-level 30-second taste labels (49,300 rows).
- ``genres.csv``         FMA genre taxonomy with parent/top-level mapping.
- ``echonest.csv``       per-track audio features (acousticness, danceability,
                          energy, instrumentalness, liveness, speechiness,
                          tempo, valence) plus track metadata.

In addition, the music-flavor-analysis project ships processed train/val
splits (``train_processed.csv`` / ``validation_processed.csv``) that include
the resolved chunk-mp3 filename in ``output/{train,validation}_chunks/``.

Two structuring decisions for the regressor's temporal-prediction goal:

1. **Sub-chunking to 15 seconds.** The labels live at 30 s. We split each
   30 s window into two 15 s sub-chunks and let both inherit the parent
   30 s taste label. This gives a sequence of 15 s chunks per track that a
   downstream temporal model can consume.

2. **Chunk records carry track-level metadata.** Genre top-level ids and
   8 echonest audio features are attached to every sub-chunk so the
   training pipeline can use them as side inputs (after Frommholz et al.,
   TISMIR 2026, who reported a +3 pp $R^2$ lift from industry-metadata
   side input on a structurally similar task).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wav2taste.constants import TARGETS

DEFAULT_CHUNK_SECONDS = 15.0
DEFAULT_PARENT_SECONDS = 30.0

# Fixed echonest column subset. The full echonest.csv has many columns
# (audio features, metadata, ranks, social, temporal); we keep just the
# eight numeric audio_features as track-level side input. Rest is dropped.
ECHONEST_AUDIO_FEATURES: tuple[str, ...] = (
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "speechiness",
    "tempo",
    "valence",
)


@dataclass
class FMAChunkRecord:
    """One 15-second sub-chunk of an FMA track.

    Attributes
    ----------
    track_id:
        FMA integer track id.
    parent_chunk_filename:
        The 30-second mp3 filename in ``output/<split>_chunks/``, e.g.
        ``000138_00.mp3``.
    parent_start, parent_end:
        Time bounds of the parent 30-second chunk in the source mp3.
    sub_idx:
        0 or 1 -- which 15-second half of the parent chunk this is.
    sub_start, sub_end:
        Time bounds of this 15-second sub-chunk inside the parent chunk
        (so always one of (0.0, 15.0) or (15.0, 30.0)).
    targets:
        ``(5,)`` float array, NaN where the parent label is missing.
    mask:
        ``(5,)`` 0/1 float array; 1 where the corresponding target is
        observed.
    genre_top_level:
        FMA top-level genre id (int) or -1 if not resolvable.
    echonest:
        ``(8,)`` float array of echonest audio features; NaN-filled where
        the track has no echonest entry.
    duration_seconds:
        Duration of the source track (from ``train/validation_processed.csv``).
    split:
        ``train`` or ``val`` (FMA-side; the unified test set is held out).
    """

    track_id: int
    parent_chunk_filename: str
    parent_start: float
    parent_end: float
    sub_idx: int
    sub_start: float
    sub_end: float
    targets: np.ndarray
    mask: np.ndarray
    genre_top_level: str = ""
    echonest: np.ndarray = field(
        default_factory=lambda: np.full(len(ECHONEST_AUDIO_FEATURES), np.nan, dtype=np.float32),
    )
    duration_seconds: float = 0.0
    split: str = "train"

    @property
    def chunk_id(self) -> str:
        """Unique identifier for this 15-second sub-chunk."""
        from pathlib import Path as _P
        return f"{_P(self.parent_chunk_filename).stem}_s{self.sub_idx}"


# =====================================================================
#   Genre + echonest metadata loaders
# =====================================================================


def load_genre_title_to_top_level(genres_csv: Path) -> dict[str, str]:
    """Map every genre title -> its FMA top-level genre title.

    FMA's ``genres.csv`` is keyed by ``genre_id`` and stores
    ``parent``/``top_level`` integer ids plus the title. We invert this so
    that the genre column in ``train_processed.csv`` (a title string like
    ``"Experimental"``) can be resolved to its top-level title in one
    lookup.
    """
    rows: list[dict[str, str]] = []
    with genres_csv.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    id_to_title: dict[int, str] = {}
    id_to_top_level_id: dict[int, int] = {}
    for row in rows:
        try:
            gid = int(row["genre_id"])
        except (KeyError, ValueError):
            continue
        id_to_title[gid] = row.get("title", "")
        try:
            id_to_top_level_id[gid] = int(row.get("top_level", gid))
        except ValueError:
            id_to_top_level_id[gid] = gid

    out: dict[str, str] = {}
    for gid, title in id_to_title.items():
        top_id = id_to_top_level_id.get(gid, gid)
        top_title = id_to_title.get(top_id, title)
        out[title] = top_title
    return out


def resolve_genre_top_level(
    genre_field: str,
    title_to_top_level: dict[str, str],
) -> str:
    """Resolve the genre column from ``train_processed.csv`` to a top-level title.

    The column is typically already a top-level title (``"Experimental"``),
    but may also be a list-like form. Returns ``""`` if unresolvable.
    """
    if not genre_field:
        return ""
    cleaned = genre_field.strip().strip("[]")
    if not cleaned:
        return ""
    # Peel off the first list element if list-like.
    if "," in cleaned:
        cleaned = cleaned.split(",")[0]
    cleaned = cleaned.strip().strip("'\"")
    return title_to_top_level.get(cleaned, cleaned)


def load_echonest_audio_features(
    echonest_csv: Path,
    columns: Iterable[str] = ECHONEST_AUDIO_FEATURES,
) -> dict[int, np.ndarray]:
    """Parse FMA's multi-row-header echonest.csv and return per-track audio features.

    The echonest.csv file has a four-row header: ``""`` / ``echonest`` /
    ``audio_features|metadata|ranks|...`` / column names. The first
    column is the track id. We load the data rows and project onto
    ``columns``.
    """
    columns = list(columns)
    header_rows: list[list[str]] = []
    with echonest_csv.open(newline="") as fh:
        reader = csv.reader(fh)
        for _ in range(4):
            header_rows.append(next(reader))
        column_names = header_rows[2]  # the row that contains 'acousticness' etc.
        col_idx_by_name: dict[str, int] = {}
        for i, name in enumerate(column_names):
            if name in columns and name not in col_idx_by_name:
                col_idx_by_name[name] = i

        out: dict[int, np.ndarray] = {}
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                track_id = int(row[0])
            except ValueError:
                continue
            features = np.full(len(columns), np.nan, dtype=np.float32)
            for j, col in enumerate(columns):
                idx = col_idx_by_name.get(col)
                if idx is None or idx >= len(row):
                    continue
                cell = row[idx].strip()
                if not cell:
                    continue
                try:
                    features[j] = float(cell)
                except ValueError:
                    continue
            out[track_id] = features
    return out


# =====================================================================
#   Processed-CSV record loader
# =====================================================================


def _to_float(s: str) -> float:
    if s is None or s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _row_targets(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Map the five sweetness/bitterness/saltiness/sourness/spiciness columns
    to a 5-vector of (targets, mask) in the canonical TARGETS order.
    """
    columns = (
        "sweetness", "bitterness", "saltiness", "sourness", "spiciness",
    )
    targets = np.zeros(len(TARGETS), dtype=np.float32)
    mask = np.zeros(len(TARGETS), dtype=np.float32)
    for c, taste, col in zip(range(len(TARGETS)), TARGETS, columns):
        value = _to_float(row.get(col, ""))
        if np.isnan(value):
            continue
        targets[c] = float(value)
        mask[c] = 1.0
    return targets, mask


def load_fma_processed(
    processed_csv: Path,
    *,
    split: str,
    genre_title_to_top_level: dict[str, str] | None = None,
    echonest: dict[int, np.ndarray] | None = None,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    parent_seconds: float = DEFAULT_PARENT_SECONDS,
) -> list[FMAChunkRecord]:
    """Load one FMA processed split into a list of 15 s sub-chunk records.

    ``processed_csv`` is one of ``output/train_processed.csv`` /
    ``output/validation_processed.csv``. Each row is one parent 30 s chunk;
    we emit ``parent_seconds // chunk_seconds`` sub-records per row, all
    inheriting the parent label.
    """
    if parent_seconds % chunk_seconds != 0:
        raise ValueError(
            f"chunk_seconds ({chunk_seconds}) must evenly divide "
            f"parent_seconds ({parent_seconds})",
        )
    n_sub = int(parent_seconds // chunk_seconds)
    records: list[FMAChunkRecord] = []
    title_to_top_level = genre_title_to_top_level or {}
    echonest = echonest or {}

    with processed_csv.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                track_id = int(row["track_id"])
            except (KeyError, ValueError):
                continue
            parent_start = _to_float(row.get("start_time", ""))
            parent_end = _to_float(row.get("end_time", ""))
            if np.isnan(parent_start) or np.isnan(parent_end):
                continue
            chunk_filename = row.get("name") or ""
            if not chunk_filename:
                continue

            targets, mask = _row_targets(row)
            duration = _to_float(row.get("duration", ""))
            if np.isnan(duration):
                duration = 0.0

            top_level = resolve_genre_top_level(row.get("genre", ""), title_to_top_level)

            track_echonest = echonest.get(
                track_id,
                np.full(len(ECHONEST_AUDIO_FEATURES), np.nan, dtype=np.float32),
            )

            for sub_idx in range(n_sub):
                sub_start = sub_idx * chunk_seconds
                sub_end = (sub_idx + 1) * chunk_seconds
                records.append(FMAChunkRecord(
                    track_id=track_id,
                    parent_chunk_filename=chunk_filename,
                    parent_start=parent_start,
                    parent_end=parent_end,
                    sub_idx=sub_idx,
                    sub_start=sub_start,
                    sub_end=sub_end,
                    targets=targets.copy(),
                    mask=mask.copy(),
                    genre_top_level=top_level,
                    echonest=track_echonest.copy(),
                    duration_seconds=duration,
                    split=split,
                ))
    return records


def load_all_fma(
    fma_root: Path,
    *,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
) -> list[FMAChunkRecord]:
    """Convenience: load both train_processed.csv and validation_processed.csv.

    Expects ``fma_root`` to contain ``meta/genres.csv``, ``meta/echonest.csv``
    and ``output/{train,validation}_processed.csv`` plus the per-split
    chunk directories.
    """
    title_to_top_level = load_genre_title_to_top_level(fma_root / "meta" / "genres.csv")
    echonest = load_echonest_audio_features(fma_root / "meta" / "echonest.csv")
    train = load_fma_processed(
        fma_root / "output" / "train_processed.csv",
        split="train",
        genre_title_to_top_level=title_to_top_level,
        echonest=echonest,
        chunk_seconds=chunk_seconds,
    )
    val = load_fma_processed(
        fma_root / "output" / "validation_processed.csv",
        split="val",
        genre_title_to_top_level=title_to_top_level,
        echonest=echonest,
        chunk_seconds=chunk_seconds,
    )
    return train + val


def chunk_path(fma_root: Path, record: FMAChunkRecord) -> Path:
    """Resolve the on-disk path of the parent 30 s mp3 chunk.

    The music-flavor-analysis preprocessing writes chunks to
    ``output/<train|validation>_chunks/<filename>.mp3``.
    """
    sub = "train_chunks" if record.split == "train" else "validation_chunks"
    return fma_root / "output" / sub / record.parent_chunk_filename


def shard_records(
    records: list[FMAChunkRecord], shard_idx: int, shard_count: int,
) -> list[FMAChunkRecord]:
    """Round-robin shard a record list across N shards.

    Round-robin (rather than contiguous slicing) keeps each shard's
    track-id distribution balanced, which matters when a single track has
    many chunks.
    """
    if shard_count <= 0:
        raise ValueError("shard_count must be >= 1")
    if not 0 <= shard_idx < shard_count:
        raise ValueError(f"shard_idx must be in [0, {shard_count}); got {shard_idx}")
    return [r for i, r in enumerate(records) if i % shard_count == shard_idx]


def serialise_records(records: list[FMAChunkRecord]) -> list[dict[str, object]]:
    """JSON-friendly serialisation, used by the cache to dump per-shard manifests."""
    out: list[dict[str, object]] = []
    for r in records:
        out.append({
            "chunk_id": r.chunk_id,
            "track_id": r.track_id,
            "parent_chunk_filename": r.parent_chunk_filename,
            "parent_start": r.parent_start,
            "parent_end": r.parent_end,
            "sub_idx": r.sub_idx,
            "sub_start": r.sub_start,
            "sub_end": r.sub_end,
            "targets": r.targets.tolist(),
            "mask": r.mask.tolist(),
            "genre_top_level": r.genre_top_level,
            "echonest": r.echonest.tolist(),
            "duration_seconds": r.duration_seconds,
            "split": r.split,
        })
    return out


def write_manifest(path: Path, records: list[FMAChunkRecord]) -> None:
    payload = {
        "n_records": len(records),
        "chunk_seconds": (
            records[0].sub_end - records[0].sub_start if records else 0.0
        ),
        "records": serialise_records(records),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
