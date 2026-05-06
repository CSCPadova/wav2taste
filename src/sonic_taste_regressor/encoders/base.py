"""Abstract base class every encoder must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class AudioEncoder(nn.Module, ABC):
    """A pluggable audio backbone that maps a waveform to a fixed-size embedding.

    Subclasses promise that:

    - ``embedding_dim`` is the size of the vector returned by ``forward``.
    - ``sample_rate`` is the SR the encoder expects on its input.
      The data pipeline resamples to this rate before calling ``forward``.
    - ``forward(waveform)`` accepts ``(B, T)`` mono float waveforms in
      ``[-1, 1]`` already at ``self.sample_rate`` and returns ``(B, embedding_dim)``.

    Implementations are expected to handle internal pooling (over time)
    themselves, so the head receives a single vector per clip.
    """

    @property
    @abstractmethod
    def embedding_dim(self) -> int: ...

    @property
    @abstractmethod
    def sample_rate(self) -> int: ...

    @abstractmethod
    def forward(self, waveform: Tensor) -> Tensor: ...

    def freeze(self) -> None:
        """Disable gradient flow through encoder parameters."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def embed(self, waveform: Tensor) -> Tensor:
        """Convenience: forward without gradients, used by the cache."""
        was_training = self.training
        self.eval()
        out = self.forward(waveform)
        self.train(was_training)
        return out
