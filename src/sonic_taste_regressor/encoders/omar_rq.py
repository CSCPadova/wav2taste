"""OMAR-RQ music foundation model (MTG-UPF).

Repo: https://github.com/MTG/omar-rq
Paper: arXiv:2507.03482
"""

from __future__ import annotations

import torch
from torch import Tensor

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register

try:
    from omar_rq import get_model as _omar_get_model
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "omar-rq is required for the 'omar-rq' encoder. "
        "Install with: uv add omar-rq",
    ) from e


@register("omar-rq")
class OMARRQEncoder(AudioEncoder):
    """OMAR-RQ embeddings, mean-pooled over time.

    Args:
        checkpoint: HF model id. Defaults to the multifeature 25 Hz FSQ variant
            recommended in the model card for general embedding extraction.
        layer: which internal layer to extract. The OMAR-RQ docs recommend
            layer 6 for downstream tasks; the last layer (logits) tends to be
            too task-specific.
    """

    def __init__(
        self,
        checkpoint: str = "mtg-upf/omar-rq-multifeature-25hz-fsq",
        layer: int = 6,
    ) -> None:
        super().__init__()
        # The OMAR-RQ Module is itself an nn.Module; register it as a child
        # so .to(device), .eval(), .parameters() etc. all just work.
        self.model = _omar_get_model(model_id=checkpoint, device="cpu")
        self._layer = layer
        # OMAR-RQ models work on 16 kHz mono.
        self._sr = int(getattr(self.model, "sample_rate", 16000))
        # Probe embedding dim by running a dummy 1-second clip.
        with torch.no_grad():
            dummy = torch.zeros(1, self._sr, dtype=torch.float32)
            emb = self.model.extract_embeddings(dummy, layers=[self._layer])
            # extract_embeddings returns (L, B, T, C)
            self._dim = int(emb.shape[-1])

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    # OMAR-RQ multifeature-25hz-fsq has 20 transformer layers (1-indexed in
    # the extract_embeddings API). Layer 0 doesn't exist for this model.
    N_LAYERS: int = 20

    def forward(self, waveform: Tensor) -> Tensor:
        # waveform: (B, T) mono float at 16 kHz.
        emb = self.model.extract_embeddings(waveform, layers=[self._layer])
        # emb: (1, B, T, C) since we pass exactly one layer.
        return emb.squeeze(0).mean(dim=1)

    def forward_layered(self, waveform: Tensor) -> Tensor:
        """Return per-layer mean-pooled embeddings: shape (B, N_LAYERS, C).

        Extracts every transformer layer in a single forward via the OMAR-RQ
        ``extract_embeddings(layers=[...])`` API.
        """
        layers = list(range(1, self.N_LAYERS + 1))
        emb = self.model.extract_embeddings(waveform, layers=layers)
        # emb: (n_layers, B, T, C). Mean-pool over time, transpose to (B, L, C).
        return emb.mean(dim=2).permute(1, 0, 2).contiguous()
