"""MTG-Jamendo dataset loading for taste-prediction pseudo-labelling.

Reads ``data/autotagging.tsv`` from the MTG-Jamendo distribution and emits a
list of fixed-length sub-chunk records that the cache/predict pipeline
can consume. Schema mirrors :mod:`wav2taste.fma` but with
considerably less per-row metadata: we only need the audio path and a
duration here, since we do not have ground-truth taste labels for
Jamendo -- the regressor produces them.

The official MTG-Jamendo ``autotagging.tsv`` is tab-separated with a
fixed leading 5-column header (``TRACK_ID  ARTIST_ID  ALBUM_ID  PATH
DURATION  TAGS...``); everything after the fifth column is the variable
tag list which we ignore. ``PATH`` is a relative ``<HH>/<id>.mp3`` path
(or ``.low.mp3``) under the dataset's audio root.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHUNK_SECONDS = 15.0
DEFAULT_AUTOTAGGING_TSV = "autotagging.tsv"


@dataclass
class JamendoChunkRecord:
    """One 15-second sub-chunk of an MTG-Jamendo track.

    Attributes
    ----------
    track_id:
        MTG-Jamendo track id string, e.g. ``"track_1234567"``.
    track_path:
        Relative audio path from the dataset audio root, e.g. ``"12/1234567.mp3"``.
    sub_idx:
        Index of the sub-chunk inside the parent track, 0-based.
    sub_start, sub_end:
        Time bounds (seconds) of this sub-chunk inside the parent audio.
    duration_seconds:
        Full track duration in seconds (from ``autotagging.tsv``).
    """

    track_id: str
    track_path: str
    sub_idx: int
    sub_start: float
    sub_end: float
    duration_seconds: float

    @property
    def chunk_id(self) -> str:
        return f"{self.track_id}_s{self.sub_idx:03d}"


# =====================================================================
#   autotagging.tsv parser
# =====================================================================


def load_jamendo_index(
    metadata_dir: Path,
    *,
    filename: str = DEFAULT_AUTOTAGGING_TSV,
) -> list[dict]:
    """Parse ``data/autotagging.tsv`` into a list of track dicts.

    Each returned dict has ``track_id``, ``artist_id``, ``album_id``,
    ``path`` and ``duration``. Tags are dropped.
    """
    tsv_path = metadata_dir / filename
    if not tsv_path.exists():
        raise FileNotFoundError(
            f"autotagging metadata not found at {tsv_path}; "
            f"expected MTG-Jamendo metadata dir to contain {filename!r}",
        )

    rows: list[dict] = []
    with tsv_path.open(newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        # Header is at least: TRACK_ID, ARTIST_ID, ALBUM_ID, PATH, DURATION, TAGS...
        if len(header) < 5:
            raise ValueError(f"unexpected autotagging.tsv header: {header}")
        for row in reader:
            if len(row) < 5:
                continue
            track_id = row[0].strip()
            if not track_id:
                continue
            try:
                duration = float(row[4])
            except ValueError:
                continue
            rows.append({
                "track_id": track_id,
                "artist_id": row[1].strip(),
                "album_id": row[2].strip(),
                "path": row[3].strip(),
                "duration": duration,
            })
    return rows


# =====================================================================
#   Chunk record construction
# =====================================================================


def build_chunk_records(
    tracks: Iterable[dict],
    *,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    min_track_seconds: float = 1.0,
) -> list[JamendoChunkRecord]:
    """Emit fixed-length sub-chunk records for every track.

    For tracks longer than ``chunk_seconds``, emit
    ``floor(duration / chunk_seconds)`` non-overlapping chunks and drop
    the trailing remainder (consistent with how the encoders see fixed-
    length windows at training time). Tracks shorter than ``chunk_seconds``
    still emit a single sub-chunk; the cache builder zero-pads the
    waveform to ``chunk_seconds`` before feeding it to the encoder.
    Tracks shorter than ``min_track_seconds`` are skipped entirely
    (degenerate audio).
    """
    records: list[JamendoChunkRecord] = []
    for t in tracks:
        duration = float(t["duration"])
        if duration < min_track_seconds:
            continue
        n_full = max(1, int(duration // chunk_seconds))
        for sub_idx in range(n_full):
            sub_start = sub_idx * chunk_seconds
            sub_end = sub_start + chunk_seconds
            records.append(JamendoChunkRecord(
                track_id=t["track_id"],
                track_path=t["path"],
                sub_idx=sub_idx,
                sub_start=sub_start,
                sub_end=sub_end,
                duration_seconds=duration,
            ))
    return records


def shard_records(
    records: list[JamendoChunkRecord],
    *,
    shard_idx: int,
    shard_count: int,
) -> list[JamendoChunkRecord]:
    """Round-robin shard a record list across ``shard_count`` shards.

    Round-robin keeps each shard's track-id distribution balanced -- a
    contiguous slice would put all of one parent's chunks in one shard
    and starve the others.
    """
    if shard_count <= 0:
        raise ValueError("shard_count must be >= 1")
    if not 0 <= shard_idx < shard_count:
        raise ValueError(f"shard_idx must be in [0, {shard_count}); got {shard_idx}")
    return [r for i, r in enumerate(records) if i % shard_count == shard_idx]


def audio_path(audio_root: Path, record: JamendoChunkRecord) -> Path:
    """Resolve the on-disk path of an MTG-Jamendo audio file."""
    return audio_root / record.track_path


def serialise_records(
    records: list[JamendoChunkRecord],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for r in records:
        out.append({
            "chunk_id": r.chunk_id,
            "track_id": r.track_id,
            "track_path": r.track_path,
            "sub_idx": r.sub_idx,
            "sub_start": r.sub_start,
            "sub_end": r.sub_end,
            "duration_seconds": r.duration_seconds,
        })
    return out
