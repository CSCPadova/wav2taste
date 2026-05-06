"""Audio Spectrogram Transformer (AST), MIT/ast-finetuned-audioset.

Module file is named ``ast_encoder.py`` to avoid colliding with stdlib ``ast``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import ASTFeatureExtractor, ASTModel

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("ast")
class ASTEncoder(AudioEncoder):
    """``MIT/ast-finetuned-audioset-10-10-0.4593`` @ 16 kHz, 768-d embedding."""

    def __init__(
        self,
        checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    ) -> None:
        super().__init__()
        self.processor = ASTFeatureExtractor.from_pretrained(checkpoint)
        self.model = ASTModel.from_pretrained(checkpoint)
        self._sr = int(self.processor.sampling_rate)
        self._dim = int(self.model.config.hidden_size)

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt")
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # AST produces a (B, T, C) sequence; the CLS token sits at position 0
        # (and the distillation token at position 1). We average them.
        cls_dist = outputs.last_hidden_state[:, :2, :].mean(dim=1)
        return cls_dist
