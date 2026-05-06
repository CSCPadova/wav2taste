"""Hand-crafted MFCC baseline. No pretrained weights, pure DSP.

Useful as a sanity-check floor: any learned model should beat this.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torchaudio.transforms import MFCC

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("mfcc")
class MFCCEncoder(AudioEncoder):
    """Mean+std pooling of MFCC coefficients."""

    def __init__(
        self,
        n_mfcc: int = 40,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 512,
        n_mels: int = 64,
    ) -> None:
        super().__init__()
        self._sr = sample_rate
        self._n_mfcc = n_mfcc
        self.mfcc = MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels},
        )

    @property
    def embedding_dim(self) -> int:
        return self._n_mfcc * 2

    @property
    def sample_rate(self) -> int:
        return self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        # waveform: (B, T) -> mfcc: (B, n_mfcc, frames)
        coeffs = self.mfcc(waveform)
        mean = coeffs.mean(dim=-1)
        std = coeffs.std(dim=-1)
        return torch.cat([mean, std], dim=-1)
