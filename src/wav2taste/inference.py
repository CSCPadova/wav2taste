"""Single, ONNX-exportable inference model: waveform -> embedding (-> tastes).

This is the deployment surface for the GPU-first / ONNX path. It wraps any
:class:`AudioEncoder` and, optionally, a trained taste head, into one
``nn.Module`` whose ``forward`` is a pure tensor graph:

    waveform (B, T) @ encoder.sample_rate  ->  embedding (B, D)
                                            ->  (embedding, tastes (B, 5))  [with head]

Design choices (see the plan / README):

- **Resampling lives outside the graph.** The graph expects audio already at
  ``encoder.sample_rate``; host-side code (``extract.py``) decodes + resamples.
  Arbitrary-ratio resampling does not export to ONNX and would pin the SR anyway.
- **Variable-length audio is handled by the host**, not the graph: it slices a
  clip into ``encoder.chunk_seconds`` windows, runs them as the batch dim, and
  mean-pools the per-window embeddings. AST/CLAP advertise a fixed window so
  their exported graph is fixed-shape along time.
- **Taste order follows ``TARGETS``** (``sweet, bitter, salty, sour, spicy``) —
  load-bearing; the head's output columns are in that order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from wav2taste.constants import TARGETS
from wav2taste.encoders import build_encoder
from wav2taste.encoders.base import AudioEncoder
from wav2taste.model import TasteRegressor

# Encoders that export more reliably with eager (non-SDPA) attention.
_PREFER_EAGER_ATTENTION = {"ast"}


class EmbeddingModel(nn.Module):
    """Encoder (+ optional taste head) as one exportable module.

    Args:
        encoder: any frozen :class:`AudioEncoder`.
        head: optional trained MLP head (``nn.Sequential`` from
            :class:`TasteRegressor`). Required if ``emit_taste`` is True.
        emit_taste: if True, ``forward`` returns ``(embedding, tastes)``;
            otherwise just ``embedding``.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        head: nn.Module | None = None,
        emit_taste: bool = False,
    ) -> None:
        super().__init__()
        if emit_taste and head is None:
            raise ValueError("emit_taste=True requires a head; pass a checkpoint.")
        self.encoder = encoder
        self.head = head
        self.emit_taste = emit_taste
        self.target_names: tuple[str, ...] = TARGETS

    @property
    def sample_rate(self) -> int:
        return self.encoder.sample_rate

    @property
    def chunk_seconds(self) -> float:
        return self.encoder.chunk_seconds

    @property
    def embedding_dim(self) -> int:
        return self.encoder.embedding_dim

    def forward(self, waveform: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        emb = self.encoder(waveform)
        if not self.emit_taste:
            return emb
        tastes = torch.sigmoid(self.head(emb))
        return emb, tastes


def build_embedding_model(
    encoder_name: str,
    checkpoint: str | Path | None = None,
    emit_taste: bool = False,
    device: str = "cpu",
    **encoder_kwargs: Any,
) -> EmbeddingModel:
    """Build an :class:`EmbeddingModel` for ``encoder_name``.

    If ``checkpoint`` (a ``runs/<name>/best.pt`` from training) is given, the
    trained head is grafted on; the backbone + any fine-tuned encoder weights
    are loaded too (``strict=False`` lets the freshly-computed front-end buffers
    coexist with the checkpoint, which predates them). Without a checkpoint the
    model emits embeddings only.
    """
    if encoder_name in _PREFER_EAGER_ATTENTION and "attn_implementation" not in encoder_kwargs:
        encoder_kwargs["attn_implementation"] = "eager"
    encoder = build_encoder(encoder_name, **encoder_kwargs)
    encoder.freeze()

    head: nn.Module | None = None
    if checkpoint is not None:
        state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        cfg = state["config"]
        target_names = tuple(cfg.get("target_names", TARGETS))
        regressor = TasteRegressor(
            encoder=encoder,
            hidden=int(cfg["hidden"]),
            dropout=float(cfg.get("dropout", 0.2)),
            n_outputs=len(target_names),
            freeze_encoder=True,
        )
        missing, _ = regressor.load_state_dict(state["state_dict"], strict=False)
        head_missing = [k for k in missing if k.startswith("head.")]
        if head_missing:
            raise RuntimeError(
                f"checkpoint {checkpoint} is missing head weights {head_missing}; "
                "is it a TasteRegressor checkpoint?",
            )
        head = regressor.head

    model = EmbeddingModel(encoder=encoder, head=head, emit_taste=emit_taste)
    model.target_names = tuple(target_names) if checkpoint is not None else TARGETS
    return model.to(device).eval()
