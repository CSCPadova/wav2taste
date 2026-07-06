"""ONNX-exportable STFT implemented as a fixed ``conv1d`` over a DFT basis.

Why not ``torch.stft`` / ``torchaudio.transforms.Spectrogram``? In this
toolchain (torch 2.11, ONNX opset 20) ``torch.stft`` is forced to return a
complex tensor and the opset-17 ``stft`` symbolic raises
``SymbolicValueError("STFT does not currently support complex types")`` — so
nothing built on it can be exported. A short-time Fourier transform is a linear
operator, so we precompute its real/imaginary DFT basis once and apply it as a
strided ``F.conv1d``. That is:

- **ONNX-exportable** — only ``conv1d`` + elementwise ops, no complex tensors;
- **batched + GPU-native** — one kernel call for the whole ``(B, T)`` batch;
- **numpy-free at runtime** — the basis lives in ``buffers`` (and serializes
  into the ONNX graph as constants).

This is the standard "nnAudio" trick. Numerical agreement with ``torch.stft``
is exact up to float error for the same window/centering.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvSTFT(nn.Module):
    """Magnitude / power spectrogram via a fixed windowed-DFT ``conv1d``.

    Args:
        n_fft: FFT size; the number of frequency bins returned is
            ``n_fft // 2 + 1``.
        hop_length: stride between frames, in samples.
        win_length: analysis window length in samples. If shorter than
            ``n_fft`` the window is zero-padded and centered inside the frame
            (matching ``torch.stft``'s convention).
        window: window function name. Only ``"hann"`` (periodic) and
            ``"none"`` (rectangular) are supported; that covers every encoder
            front-end we ship.
        center: if True, reflect-pad the signal by ``n_fft // 2`` on both sides
            so frame ``t`` is centered at ``t * hop_length`` (the librosa /
            ``torch.stft`` default). If False, frames start at the left edge.
        power: ``1.0`` returns magnitude ``sqrt(re^2 + im^2)``; ``2.0`` returns
            power ``re^2 + im^2``.
    """

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int | None = None,
        window: str = "hann",
        center: bool = True,
        power: float = 2.0,
    ) -> None:
        super().__init__()
        if power not in (1.0, 2.0):
            raise ValueError(f"power must be 1.0 or 2.0, got {power}")
        win_length = win_length or n_fft
        if win_length > n_fft:
            raise ValueError(f"win_length ({win_length}) must be <= n_fft ({n_fft})")

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.center = center
        self.power = power
        self.pad = n_fft // 2

        if window == "hann":
            win = torch.hann_window(win_length, periodic=True)
        elif window == "none":
            win = torch.ones(win_length)
        else:
            raise ValueError(f"unsupported window {window!r}; use 'hann' or 'none'")

        # Center the (possibly shorter) window inside an n_fft-long frame.
        if win_length < n_fft:
            padded = torch.zeros(n_fft)
            start = (n_fft - win_length) // 2
            padded[start : start + win_length] = win
            win = padded

        # DFT basis: X[k] = sum_n x[n] * w[n] * exp(-2j*pi*k*n/N), k = 0..n_fft//2.
        n_freqs = n_fft // 2 + 1
        k = torch.arange(n_freqs).unsqueeze(1)          # (F, 1)
        n = torch.arange(n_fft).unsqueeze(0)            # (1, n_fft)
        angle = 2.0 * math.pi * k * n / n_fft           # (F, n_fft)
        real = torch.cos(angle) * win                   # (F, n_fft)
        imag = -torch.sin(angle) * win                  # (F, n_fft)
        # conv1d weight layout: (out_channels=F, in_channels=1, kernel=n_fft).
        self.register_buffer("fwd_real", real.unsqueeze(1).float())
        self.register_buffer("fwd_imag", imag.unsqueeze(1).float())

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    def forward(self, waveform: Tensor) -> Tensor:
        """``(B, T)`` waveform -> ``(B, n_freqs, n_frames)`` real spectrogram."""
        x = waveform.unsqueeze(1)  # (B, 1, T)
        if self.center:
            x = F.pad(x, (self.pad, self.pad), mode="reflect")
        real = F.conv1d(x, self.fwd_real, stride=self.hop_length)  # (B, F, frames)
        imag = F.conv1d(x, self.fwd_imag, stride=self.hop_length)
        spec = real * real + imag * imag  # power
        if self.power == 1.0:
            # eps keeps the gradient finite at zero; negligible for inference.
            spec = torch.sqrt(spec + 1e-12)
        return spec
