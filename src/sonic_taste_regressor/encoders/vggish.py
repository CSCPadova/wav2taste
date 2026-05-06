"""Google VGGish, the AudioSet-pretrained CNN.

PyTorch port via the ``torchvggish`` PyPI package. We use the post-PCA
*off* variant so the head sees raw 128-d float embeddings rather than
PCA-quantized uint8s. Each 0.96-second segment produces one embedding;
we mean-pool the per-clip segments to a single vector — matching every
other encoder's contract.
"""

from __future__ import annotations

try:
    from torchvggish import vggish, vggish_input
except ImportError as e:  # pragma: no cover - optional heavy dep
    raise ImportError(
        "VGGish encoder needs the 'torchvggish' package: pip install torchvggish"
    ) from e

import torch
from torch import Tensor

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register


@register("vggish")
class VGGishEncoder(AudioEncoder):
    """Google VGGish (AudioSet) @ 16 kHz, 128-d embedding (mean over 0.96-s segments)."""

    SR = 16_000
    DIM = 128

    def __init__(self) -> None:
        super().__init__()
        self.model = vggish(postprocess=False)

    @property
    def embedding_dim(self) -> int:
        return self.DIM

    @property
    def sample_rate(self) -> int:
        return self.SR

    def forward(self, waveform: Tensor) -> Tensor:
        out: list[Tensor] = []
        for w in waveform:
            arr = w.detach().cpu().numpy()
            examples = vggish_input.waveform_to_examples(arr, self.SR, return_tensor=True)
            if examples.numel() == 0:
                # Clip shorter than one VGGish window (~0.96 s) — emit zero embedding.
                out.append(torch.zeros(self.DIM, device=waveform.device))
                continue
            examples = examples.to(waveform.device)
            seg_emb = self.model(examples)  # (N, 128)
            out.append(seg_emb.mean(dim=0))
        return torch.stack(out)
