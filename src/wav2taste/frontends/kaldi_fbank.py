"""Kaldi-style log-mel fbank for AST, as a pure-torch ONNX-exportable module.

The Audio Spectrogram Transformer (``MIT/ast-finetuned-audioset``) is trained on
features produced by ``torchaudio.compliance.kaldi.fbank`` with
``num_mel_bins=128, window_type="hanning"`` followed by AudioSet normalization
``(x - (-4.2677393)) / (4.5689974 * 2)`` and pad/truncate to 1024 frames
(see transformers' ``ASTFeatureExtractor``).

``kaldi.fbank`` is torch-native, but it operates on a single clip at a time and
threads numpy through ``ASTFeatureExtractor``. This module reimplements the same
recipe as a *batched* graph built on :class:`LogMelSpectrogram`. It is a clean
reimplementation, not bit-exact Kaldi: Kaldi's per-frame dithering / DC removal /
windowed pre-emphasis are approximated by a single global pre-emphasis, which the
project accepts (front-end drift is tolerated).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wav2taste.frontends.melscale import LogMelSpectrogram

# AudioSet statistics baked into ASTFeatureExtractor.
AUDIOSET_MEAN = -4.2677393
AUDIOSET_STD = 4.5689974


class AstFbank(nn.Module):
    """``(B, T)`` waveform @ 16 kHz -> ``(B, target_frames, n_mels)`` for AST.

    Output layout matches ``ASTModel``'s ``input_values`` (time-major mel).
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mels: int = 128,
        target_frames: int = 1024,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        f_min: float = 20.0,
        f_max: float = 8_000.0,
        preemphasis: float = 0.97,
        mean: float = AUDIOSET_MEAN,
        std: float = AUDIOSET_STD,
    ) -> None:
        super().__init__()
        self.target_frames = target_frames
        self.preemphasis = preemphasis
        self.mean = mean
        # ASTFeatureExtractor divides by (std * 2); replicate exactly.
        self.std2 = std * 2.0
        self.logmel = LogMelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            mel_scale="htk",       # ~ kaldi mel (same warping up to a constant)
            norm=None,
            power=2.0,
            center=False,          # kaldi frames start at the left edge
            log_mode="ln",
            log_floor=1.192092955078125e-07,  # kaldi mel_floor
        )

    def forward(self, waveform: Tensor) -> Tensor:
        if self.preemphasis:
            # y[n] = x[n] - a * x[n-1]; pad the first sample to keep length T.
            shifted = F.pad(waveform[:, :-1], (1, 0))
            waveform = waveform - self.preemphasis * shifted
        mel = self.logmel(waveform)            # (B, n_mels, frames)
        mel = mel.transpose(1, 2)              # (B, frames, n_mels)
        mel = (mel - self.mean) / self.std2

        # Pad/truncate the time axis to exactly target_frames so the AST
        # positional grid (and the ONNX graph) stays fixed-shape.
        n_frames = mel.shape[1]
        if n_frames < self.target_frames:
            mel = F.pad(mel, (0, 0, 0, self.target_frames - n_frames))
        elif n_frames > self.target_frames:
            mel = mel[:, : self.target_frames, :]
        return mel
