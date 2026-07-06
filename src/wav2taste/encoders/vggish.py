"""Google VGGish, the AudioSet-pretrained CNN — GPU-native, ONNX-exportable.

PyTorch weights come from the ``torchvggish`` package, but the original
``vggish_input.waveform_to_examples`` feature extractor is numpy/librosa-based
and forced a per-clip Python loop with a CPU round-trip (slow on GPU, not
traceable). We replace it with a batched torch :class:`LogMelSpectrogram`
front-end and a single reshape into VGGish's 0.96-second (96-frame) patches, so
``forward`` is one GPU tensor graph that ``torch.onnx.export`` can trace.

We keep the ``postprocess=False`` variant so the head sees raw 128-d float
embeddings (not PCA-quantized uint8s). Per-clip patches are mean-pooled to a
single vector — matching every other encoder's contract.
"""

from __future__ import annotations

try:
    from torchvggish import vggish
except ImportError as e:  # pragma: no cover - optional heavy dep
    raise ImportError(
        "VGGish encoder needs the 'torchvggish' package: pip install torchvggish"
    ) from e

import torch
from torch import Tensor

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import register
from wav2taste.frontends import LogMelSpectrogram


@register("vggish")
class VGGishEncoder(AudioEncoder):
    """Google VGGish (AudioSet) @ 16 kHz, 128-d embedding (mean over 0.96-s patches)."""

    SR = 16_000
    DIM = 128
    FRAMES_PER_PATCH = 96  # VGGish: 0.96 s at a 10 ms mel hop
    N_MELS = 64

    def __init__(self) -> None:
        super().__init__()
        # vggish(postprocess=False) downloads + loads the pretrained VGG weights;
        # we use only the CNN (`self.model`), never its numpy preprocessing.
        self.model = vggish(postprocess=False)
        self.frontend = LogMelSpectrogram(
            sample_rate=self.SR,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=self.N_MELS,
            f_min=125.0,
            f_max=7500.0,
            mel_scale="htk",
            power=1.0,            # VGGish uses a magnitude (not power) spectrogram
            center=False,
            log_mode="add_offset",
            log_offset=0.01,      # vggish_params.LOG_OFFSET
        )

    @property
    def embedding_dim(self) -> int:
        return self.DIM

    @property
    def sample_rate(self) -> int:
        return self.SR

    def forward(self, waveform: Tensor) -> Tensor:
        """``(B, T)`` waveform -> ``(B, 128)`` embedding."""
        logmel = self.frontend(waveform)          # (B, n_mels, frames)
        logmel = logmel.transpose(1, 2)           # (B, frames, n_mels)

        p = self.FRAMES_PER_PATCH
        n_frames = logmel.shape[1]
        if n_frames < p:
            # Clip shorter than one 0.96-s patch: pad up so we always emit >=1
            # patch (keeps the graph shape-stable instead of a zero embedding).
            logmel = torch.nn.functional.pad(logmel, (0, 0, 0, p - n_frames))
            n_frames = p

        n_patches = n_frames // p
        logmel = logmel[:, : n_patches * p, :]    # drop the ragged tail
        b = logmel.shape[0]
        # (B, n_patches, 96, n_mels) -> (B*n_patches, 1, 96, n_mels)
        patches = logmel.reshape(b, n_patches, p, self.N_MELS).reshape(
            b * n_patches, 1, p, self.N_MELS,
        )
        emb = self.model(patches)                 # (B*n_patches, 128)
        emb = emb.reshape(b, n_patches, self.DIM)
        return emb.mean(dim=1)                    # (B, 128)
