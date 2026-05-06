"""Encoder + MLP head with masked target outputs."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sonic_taste_regressor.constants import TARGETS
from sonic_taste_regressor.encoders.base import AudioEncoder


class TasteRegressor(nn.Module):
    """Frozen-or-fine-tuned encoder + small MLP, sigmoid output in ``[0, 1]``.

    Args:
        encoder: any :class:`AudioEncoder`.
        hidden: width of the hidden MLP layer.
        dropout: dropout on the hidden layer.
        n_outputs: number of regression targets predicted by the head.
        freeze_encoder: if True, encoder parameters do not receive gradients.
            This is the default and the right choice for ablations: we vary
            the encoder, not its training dynamics. Set False for full
            fine-tuning experiments.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        hidden: int = 256,
        dropout: float = 0.2,
        n_outputs: int = len(TARGETS),
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.frozen = freeze_encoder
        if freeze_encoder:
            encoder.freeze()

        self.head = nn.Sequential(
            nn.Linear(encoder.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def encode(self, waveform: Tensor) -> Tensor:
        if self.frozen:
            with torch.no_grad():
                return self.encoder(waveform)
        return self.encoder(waveform)

    def forward(self, waveform: Tensor) -> Tensor:
        emb = self.encode(waveform)
        logits = self.head(emb)
        return torch.sigmoid(logits)

    def forward_from_embedding(self, embedding: Tensor) -> Tensor:
        """Skip the encoder; use this with the embedding cache for fast training."""
        return torch.sigmoid(self.head(embedding))
