"""LAION CLAP audio tower (HTSAT) for music-aware embeddings."""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import ClapAudioModel, ClapProcessor

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("clap")
class CLAPEncoder(AudioEncoder):
    """``laion/clap-htsat-unfused`` audio tower, 512-d embedding @ 48 kHz."""

    def __init__(self, checkpoint: str = "laion/clap-htsat-unfused") -> None:
        super().__init__()
        self.processor = ClapProcessor.from_pretrained(checkpoint)
        self.model = ClapAudioModel.from_pretrained(checkpoint)
        self._sr = int(self.processor.feature_extractor.sampling_rate)
        # Probe embedding dim by inspecting the projection / pooler config.
        self._dim = int(self.model.config.hidden_size)

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    def forward(self, waveform: Tensor) -> Tensor:
        # ClapProcessor expects a list of 1-D numpy arrays at the right SR.
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(
            audios=arrs, sampling_rate=self._sr, return_tensors="pt"
        )
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # pooler_output: (B, hidden_size) when present; fall back to last hidden mean.
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state.mean(dim=1)
        return pooled

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer mean-pooled audio embeddings: shape (B, n_layers, C).

        HTSAT exposes a tuple of ``hidden_states`` analogous to a transformer
        encoder; we mean-pool each layer's spatial dimension to match the
        default pooling pattern used elsewhere.
        """
        arrs = [w.detach().cpu().numpy() for w in waveform]
        inputs = self.processor(audios=arrs, sampling_rate=self._sr, return_tensors="pt")
        inputs = {k: v.to(waveform.device) for k, v in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        # HTSAT hidden states can be 4-D (B, C, H, W); flatten H,W for pooling.
        per_layer = []
        for h in outputs.hidden_states:
            if h.ndim == 4:
                pooled = h.mean(dim=(2, 3))                # (B, C)
            elif h.ndim == 3:
                pooled = h.mean(dim=1)                     # (B, C)
            else:
                pooled = h.flatten(1).mean(dim=1, keepdim=True)
            per_layer.append(pooled)
        return torch.stack(per_layer, dim=1)
