"""PANNs CNN14 — the canonical big-CNN AudioSet baseline.

Loads the AudioSet-pretrained CNN14 from the PANNs paper (Kong et al. 2020)
via the ``panns-inference`` package. We bypass the package's own
``AudioTagging`` wrapper (which shells out to ``wget`` and forces DataParallel)
and instantiate the underlying ``Cnn14`` directly with weights pulled to the
torch hub cache. The 2048-d post-FC embedding is the model's standard
penultimate representation.
"""

from __future__ import annotations

import logging
from pathlib import Path

from panns_inference.models import Cnn14

import torch
from torch import Tensor
from torch.hub import download_url_to_file

from sonic_taste_regressor.encoders.base import AudioEncoder
from sonic_taste_regressor.encoders.registry import register

log = logging.getLogger(__name__)

PANNS_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"


def _ensure_weights() -> Path:
    # Park weights under torch.hub's dir so $TORCH_HOME redirects them — same
    # mechanism torchvggish uses, lets the cluster point everything at NFS.
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "Cnn14_mAP=0.431.pth"
    if ckpt.exists() and ckpt.stat().st_size > 3e8:
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading PANNs CNN14 weights to %s", ckpt)
    download_url_to_file(PANNS_URL, str(ckpt), progress=False)
    return ckpt


@register("panns")
class PANNsEncoder(AudioEncoder):
    """PANNs CNN14 (AudioSet) @ 32 kHz, 2048-d embedding."""

    SR = 32_000
    DIM = 2048

    def __init__(self) -> None:
        super().__init__()
        ckpt = _ensure_weights()
        self.model = Cnn14(
            sample_rate=self.SR, window_size=1024, hop_size=320,
            mel_bins=64, fmin=50, fmax=14_000, classes_num=527,
        )
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])

    @property
    def embedding_dim(self) -> int:
        return self.DIM

    @property
    def sample_rate(self) -> int:
        return self.SR

    def forward(self, waveform: Tensor) -> Tensor:
        # Cnn14 builds its own mel spectrogram from the raw waveform.
        out = self.model(waveform)
        return out["embedding"]
