"""HuBERT — speech-domain SSL as a deliberate negative-control encoder.

Trained on LibriSpeech (no music). Gives the ablation a clean signal on whether
*music-specific* pretraining buys anything for taste regression: if HuBERT
matches MERT/omar-rq, the cues live in low-level acoustics; if it lags, the
music pretraining is doing real work.
"""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import AutoFeatureExtractor, AutoModel

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("hubert")
class HuBERTEncoder(AudioEncoder):
    """``facebook/hubert-base-ls960`` @ 16 kHz, 768-d embedding (mean over time)."""

    def __init__(self, checkpoint: str = "facebook/hubert-base-ls960") -> None:
        super().__init__()
        self.processor = AutoFeatureExtractor.from_pretrained(checkpoint)
        self.model = AutoModel.from_pretrained(checkpoint)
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
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1)

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer mean-pooled embeddings: shape (B, n_layers, C)."""
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(arrs, sampling_rate=self._sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        return torch.stack([h.mean(dim=1) for h in outputs.hidden_states], dim=1)
