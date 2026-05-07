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
        feats = self.preprocess_to_input_features(waveform)
        return self.forward_with_input_features(feats)

    def preprocess_to_input_features(self, waveform: Tensor) -> Tensor:
        """Run the AST feature extractor over a (B, T) waveform and return the
        post-processor mel-spec tensor (B, T_mel, F_mel) on the same device.

        Saliency / IG analyses take gradients on this tensor — keeping the
        processor outside the gradient tape avoids the numpy round-trip that
        would otherwise break backprop.
        """
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt")
        return inputs["input_values"].to(waveform.device)

    def forward_with_input_features(self, input_features: Tensor) -> Tensor:
        """Run AST over a pre-extracted mel-spec tensor and return the pooled
        CLS+distill embedding. Differentiable end-to-end in `input_features`.
        """
        outputs = self.model(input_values=input_features)
        cls_dist = outputs.last_hidden_state[:, :2, :].mean(dim=1)
        return cls_dist
