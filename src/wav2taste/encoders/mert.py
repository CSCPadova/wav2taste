"""MERT music representation model (m-a-p)."""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import register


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
        # MERT's Wav2Vec2FeatureExtractor only does per-clip zero-mean/unit-var
        # normalization (no mel). We replicate it as a batched torch op so the
        # fast path needs no numpy round-trip and exports to ONNX.
        self._do_normalize = bool(getattr(self.processor, "do_normalize", True))

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    def _normalize(self, waveform: Tensor) -> Tensor:
        if not self._do_normalize:
            return waveform
        # Match transformers' zero_mean_unit_var_norm: population variance, eps=1e-7.
        mean = waveform.mean(dim=1, keepdim=True)
        var = waveform.var(dim=1, keepdim=True, unbiased=False)
        return (waveform - mean) / torch.sqrt(var + 1e-7)

    def forward(self, waveform: Tensor) -> Tensor:
        """Fast, batched, ONNX-exportable path: torch z-norm -> MERT -> mean-pool."""
        x = self._normalize(waveform)
        outputs = self.model(input_values=x)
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
