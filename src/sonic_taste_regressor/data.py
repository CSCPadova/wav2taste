"""HF dataset loading + masked 5-target tensors.

The dataset on the Hub stores an ``audio_path`` column pointing to wav files
inside the same repo, plus 13 rating columns and a ``split`` column.
This module:

- loads the dataset and filters to the 5 taste targets,
- exposes a per-split PyTorch ``Dataset`` returning ``(audio, targets, mask)``,
- handles per-encoder resampling on the fly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.utils.data import Dataset

from sonic_taste_regressor.constants import DATASET_ID, TARGETS

log = logging.getLogger(__name__)


@dataclass
class Sample:
    """One row served to the model."""
    id: str
    audio: Tensor       # (T,) float32, mono, at the encoder's target SR
    targets: Tensor     # (5,) float32; NaN cells replaced with 0.0
    mask: Tensor        # (5,) float32; 1.0 where the rating is observed

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "audio": self.audio, "targets": self.targets, "mask": self.mask}


class TasteDataset(Dataset[Sample]):
    """PyTorch Dataset over one split of the HF dataset.

    Args:
        split: one of ``train`` / ``val`` / ``test``.
        target_sr: sample rate the encoder expects. Audio is resampled
            on the fly.
        max_seconds: optional hard truncation in seconds. ``None`` keeps the
            full clip. Useful for transformer encoders with a max length
            (e.g. AST's 10.24-second window).
        dataset_id: HF repo id; override for local copies or forks.
        cache_dir: passed through to ``load_dataset`` for control over disk usage.
    """

    def __init__(
        self,
        split: str,
        target_sr: int,
        max_seconds: float | None = None,
        dataset_id: str = DATASET_ID,
        cache_dir: str | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split!r}")

        ds = load_dataset(dataset_id, split="train", cache_dir=cache_dir)
        ds = ds.filter(lambda r: r["split"] == split)
        # Audio files live alongside the parquet in the same Hub repo. We avoid
        # `cast_column(... Audio())` because datasets 4.x rejects the
        # large_string -> Audio struct cast; instead we resolve+decode each
        # file manually in __getitem__ via hf_hub_download + torchaudio.
        self._ds = ds
        self._dataset_id = dataset_id
        self._target_sr = target_sr
        self._max_samples = int(max_seconds * target_sr) if max_seconds else None

        log.info(
            "TasteDataset[%s]: %d rows, target_sr=%d, max_seconds=%s",
            split, len(ds), target_sr, max_seconds,
        )

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> Sample:
        row = self._ds[idx]
        local_path = hf_hub_download(
            repo_id=self._dataset_id,
            filename=row["audio_path"],
            repo_type="dataset",
        )
        # soundfile uses bundled libsndfile and avoids torchaudio's torchcodec
        # path, which would require FFmpeg shared libs that aren't on the
        # cluster compute nodes. Returns (T,) for mono or (T, C) for stereo.
        arr, sr = sf.read(local_path, dtype="float32", always_2d=False)
        wav = torch.from_numpy(arr)
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
        if sr != self._target_sr:
            wav = torchaudio.functional.resample(wav, sr, self._target_sr)
        if self._max_samples is not None and wav.shape[0] > self._max_samples:
            wav = wav[: self._max_samples]

        targets = torch.zeros(len(TARGETS), dtype=torch.float32)
        mask = torch.zeros(len(TARGETS), dtype=torch.float32)
        for i, col in enumerate(TARGETS):
            v = row[col]
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                targets[i] = float(v)
                mask[i] = 1.0

        return Sample(id=row["id"], audio=wav, targets=targets, mask=mask)


def collate(batch: list[Sample]) -> dict[str, Any]:
    """Right-pad waveforms to the longest in the batch, stack targets/masks."""
    max_len = max(s.audio.shape[0] for s in batch)
    audios = torch.zeros(len(batch), max_len, dtype=torch.float32)
    for i, s in enumerate(batch):
        audios[i, : s.audio.shape[0]] = s.audio
    targets = torch.stack([s.targets for s in batch])
    masks = torch.stack([s.mask for s in batch])
    ids = [s.id for s in batch]
    return {"id": ids, "audio": audios, "targets": targets, "mask": masks}


def resample_if_needed(waveform: Tensor, src_sr: int, dst_sr: int) -> Tensor:
    if src_sr == dst_sr:
        return waveform
    return torchaudio.functional.resample(waveform, src_sr, dst_sr)
