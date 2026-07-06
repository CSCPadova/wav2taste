"""Torch-native, ONNX-exportable audio feature front-ends.

These replace the numpy/librosa/HF feature extractors that previously sat in
front of each encoder and broke GPU batching + ONNX export. Every module here is
a pure-torch ``nn.Module``: ``forward`` contains no numpy, no Python loops, and
no ``torch.stft`` (see :mod:`.stft` for why), so the whole
``waveform -> embedding`` path traces into a single ONNX graph.
"""

from __future__ import annotations

from wav2taste.frontends.kaldi_fbank import AstFbank
from wav2taste.frontends.melscale import LogMelSpectrogram
from wav2taste.frontends.stft import ConvSTFT

__all__ = ["AstFbank", "ConvSTFT", "LogMelSpectrogram"]
