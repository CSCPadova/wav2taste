"""Meta Encodec neural audio codec, used as a continuous-latent encoder.

We tap the SEANet encoder *before* the residual vector quantizer, so we get
the dense pre-quantization latent rather than discrete codes — that's the
richer representation for downstream regression. Time dimension is mean-pooled
to a single vector per clip, matching the contract every other encoder uses.
"""

from __future__ import annotations

from torch import Tensor
from transformers import AutoProcessor, EncodecModel

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("encodec")
class EncodecEncoder(AudioEncoder):
    """``facebook/encodec_24khz`` @ 24 kHz, 128-d embedding (mean over time)."""

    def __init__(self, checkpoint: str = "facebook/encodec_24khz") -> None:
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = EncodecModel.from_pretrained(checkpoint)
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
        inputs = self.processor(raw_audio=arrs, sampling_rate=self._sr, return_tensors="pt")
        input_values = inputs["input_values"].to(waveform.device)  # (B, 1, T)
        # encoder.forward returns the pre-quantization latent (B, hidden_size, T').
        latent = self.model.encoder(input_values)
        return latent.mean(dim=-1)
