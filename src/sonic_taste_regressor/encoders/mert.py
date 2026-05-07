"""MERT music representation model (m-a-p)."""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("mert")
class MERTEncoder(AudioEncoder):
    """``m-a-p/MERT-v1-95M`` @ 24 kHz; mean-pools the last hidden state by default.

    Args:
        checkpoint: HF id of any MERT variant.
        layer: which transformer layer to read embeddings from.
            ``-1`` (default) is the final layer; intermediate layers are often
            stronger for downstream tasks (see the MERT paper).
    """

    def __init__(
        self,
        checkpoint: str = "m-a-p/MERT-v1-95M",
        layer: int = -1,
    ) -> None:
        super().__init__()
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, output_hidden_states=True)
        self._sr = int(self.processor.sampling_rate)
        self._dim = int(self.model.config.hidden_size)
        self._layer = layer

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # hidden_states: tuple of (B, T, C) per layer. Index -1 = last layer.
        hidden = outputs.hidden_states[self._layer]
        return hidden.mean(dim=1)

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer mean-pooled embeddings: shape (B, n_layers, C)."""
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        per_layer = torch.stack([h.mean(dim=1) for h in outputs.hidden_states], dim=1)
        return per_layer
