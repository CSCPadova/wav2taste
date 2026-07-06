"""Torch-native MULE encoder.

MULE (SiriusXM/Pandora's SF-NFNet-F0 music representation) was originally a
**TensorFlow/Keras** model: it pulled TF (with an old CUDA dependency), ran a
file-based ``Analysis`` pipeline, and round-tripped every clip through a
tempfile — not batched, not ONNX-exportable. That legacy encoder has been
removed; this module is its drop-in replacement.

It wraps a PyTorch port of MULE whose weights live on the Hugging Face Hub as
``safetensors``. The port itself (TF -> PyTorch weight conversion + numerical
verification) is the standalone ``mule-torch`` package (a core dependency;
``pip install mule-torch``), which publishes:

- ``model.safetensors`` + ``config.json`` to the HF repo (default below), and
- the ``mule_torch`` Python package with the ``nn.Module`` architecture.

The registry imports this module (see ``encoders/__init__.py``): it registers
the name ``"mule"`` so the cache layout (``~/.cache/.../mule/``), the
``--encoder mule`` CLI flag, and every downstream consumer keep working
unchanged — now batched, GPU-native, and ONNX-exportable. The 96-band mel
front-end lives inside ``MuleModel`` (verified cosine ``0.9999999`` against the
original TF pipeline end-to-end).
"""

from __future__ import annotations

import torch
from torch import Tensor

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import register

# Default HF repo the `mule-torch` conversion publishes the weights to.
DEFAULT_HF_REPO = "matteospanio/mule"


@register("mule")
class MULETorchEncoder(AudioEncoder):
    """MULE (1728-d, 16 kHz) as a torch-native, ONNX-exportable encoder.

    Weights are loaded from a Hugging Face repo as ``safetensors`` rather than
    the 250 MB Keras blob. The mean-pooled 1728-d clip embedding matches the
    contract of the original :class:`MULEEncoder`.

    Args:
        hf_repo: HF repo id holding ``model.safetensors`` + ``config.json``.
        revision: optional HF revision/tag to pin.
        model_dir: optional local dir with the safetensors (skips the download).
    """

    EMBEDDING_DIM = 1728
    SAMPLE_RATE = 16_000

    def __init__(
        self,
        hf_repo: str = DEFAULT_HF_REPO,
        revision: str | None = None,
        model_dir: str | None = None,
    ) -> None:
        super().__init__()
        try:
            from mule_torch import MuleModel  # the standalone port package
        except ImportError as e:  # pragma: no cover - optional dep missing
            raise ImportError(
                "torch-native MULE needs the 'mule-torch' package. Install it "
                "with `uv sync` (it is a core dependency) or `pip install "
                "mule-torch`. Weights download automatically from the HF Hub "
                f"({DEFAULT_HF_REPO}); set $MULE_TORCH_DIR for an offline copy.",
            ) from e

        self.model = MuleModel.from_pretrained(
            hf_repo, revision=revision, model_dir=model_dir,
        )

    @property
    def embedding_dim(self) -> int:
        return self.EMBEDDING_DIM

    @property
    def sample_rate(self) -> int:
        return self.SAMPLE_RATE

    def forward(self, waveform: Tensor) -> Tensor:
        """``(B, T)`` waveform @ 16 kHz -> ``(B, 1728)`` mean-pooled embedding."""
        # The torch MuleModel computes its mel front-end + backbone + 2-s-timeline
        # mean-pool internally, returning one vector per clip.
        return self.model(waveform)
