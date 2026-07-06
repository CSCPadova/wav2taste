"""Encoder + MLP head with masked target outputs."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from wav2taste.constants import TARGETS
from wav2taste.encoders.base import AudioEncoder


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


class GatedFusionRegressor(nn.Module):
    """Late fusion across encoders: per-encoder projections, a per-target softmax
    gate that weights encoders, and one small head per target. Operates on a dict
    ``{encoder_name: embedding (B, dim)}`` so it composes with the embedding cache.
    """

    def __init__(self, input_dims: dict[str, int], hidden: int, dropout: float, n_outputs: int) -> None:
        super().__init__()
        self.names = list(input_dims)
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden),
                    nn.GELU(),
                )
                for name, dim in input_dims.items()
            }
        )
        total_dim = sum(input_dims.values())
        self.gate = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(self.names) * n_outputs),
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, 1),
                )
                for _ in range(n_outputs)
            ]
        )

    def forward(self, embeddings: dict[str, Tensor]) -> Tensor:
        projected = [self.projections[name](embeddings[name]) for name in self.names]
        stacked = torch.stack(projected, dim=1)
        fused_input = torch.cat([embeddings[name] for name in self.names], dim=1)
        n_outputs = len(self.heads)
        gate_logits = self.gate(fused_input).view(fused_input.shape[0], n_outputs, len(self.names))
        weights = torch.softmax(gate_logits, dim=-1)
        context = torch.einsum("bte,beh->bth", weights, stacked)
        outputs = [head(context[:, i, :]) for i, head in enumerate(self.heads)]
        return torch.sigmoid(torch.cat(outputs, dim=1))
