"""Log-mel spectrogram front-end, composed from :class:`ConvSTFT`.

Everything here is a pure-torch ``nn.Module`` whose ``forward`` contains no
numpy and no Python loops, so it batches on the GPU and exports to ONNX. The
mel filterbank is built **once** at construction (via
``torchaudio.functional.melscale_fbanks`` — torch-native, no librosa) and kept
as a buffer; the ``forward`` is just ``conv1d-STFT -> matmul -> log``.

This is a *clean* reimplementation, not a bit-exact clone of any particular
library's mel: the project accepts small numerical drift from the original
numpy/HF features (caches are rebuilt and heads re-trained).
"""

from __future__ import annotations

import torch
import torchaudio.functional as AF
from torch import Tensor, nn

from wav2taste.frontends.stft import ConvSTFT

# Supported log compressions.
#   add_offset : log(mel + offset)            -- VGGish (LOG_OFFSET = 0.01)
#   ln         : log(clamp(mel, eps))         -- Kaldi-style log mel energies (AST)
#   log10_db   : 10 * log10(clamp(mel, amin)) -- dB-style (CLAP)
_LOG_MODES = ("add_offset", "ln", "log10_db")


class LogMelSpectrogram(nn.Module):
    """``(B, T)`` waveform -> ``(B, n_mels, n_frames)`` log-mel spectrogram.

    Args:
        sample_rate: input sample rate (used to place the mel filters).
        n_fft / win_length / hop_length: STFT geometry, in samples.
        n_mels: number of mel bands.
        f_min / f_max: mel filterbank frequency range in Hz.
        mel_scale: ``"htk"`` or ``"slaney"`` mel warping.
        norm: ``None`` or ``"slaney"`` filter normalization.
        power: ``1.0`` (magnitude, e.g. VGGish) or ``2.0`` (power) spectrogram.
        center: STFT centering (see :class:`ConvSTFT`).
        log_mode: log compression, one of ``add_offset`` / ``ln`` / ``log10_db``.
        log_offset: additive offset for ``add_offset`` mode.
        log_floor: clamp floor for ``ln`` / ``log10_db`` modes.
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        n_mels: int,
        f_min: float = 0.0,
        f_max: float | None = None,
        mel_scale: str = "htk",
        norm: str | None = None,
        power: float = 2.0,
        center: bool = True,
        log_mode: str = "ln",
        log_offset: float = 0.01,
        log_floor: float = 1e-10,
    ) -> None:
        super().__init__()
        if log_mode not in _LOG_MODES:
            raise ValueError(f"log_mode must be one of {_LOG_MODES}, got {log_mode!r}")
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.log_mode = log_mode
        self.log_offset = log_offset
        self.log_floor = log_floor

        self.stft = ConvSTFT(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window="hann",
            center=center,
            power=power,
        )

        f_max = f_max if f_max is not None else sample_rate / 2.0
        # (n_freqs, n_mels); store transposed as (n_mels, n_freqs) for matmul.
        fb = AF.melscale_fbanks(
            n_freqs=self.stft.n_freqs,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm=norm,
            mel_scale=mel_scale,
        )
        self.register_buffer("mel_fb", fb.t().contiguous().float())  # (n_mels, n_freqs)

    def forward(self, waveform: Tensor) -> Tensor:
        spec = self.stft(waveform)              # (B, n_freqs, frames)
        mel = torch.matmul(self.mel_fb, spec)   # (B, n_mels, frames)
        if self.log_mode == "add_offset":
            return torch.log(mel + self.log_offset)
        if self.log_mode == "ln":
            return torch.log(torch.clamp(mel, min=self.log_floor))
        # log10_db
        return 10.0 * torch.log10(torch.clamp(mel, min=self.log_floor))
