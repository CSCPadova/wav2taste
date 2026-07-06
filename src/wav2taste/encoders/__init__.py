"""Encoder registry. Each encoder is opt-in via name.

Add a new encoder in three steps:

1. Create ``encoders/<name>.py`` with a class that subclasses
   :class:`AudioEncoder` and is decorated with ``@register("<name>")``.
2. Import it from this file (inside the try/except block) so the registry
   gets populated on import.
3. The new name is now usable on the CLI as ``--encoder <name>``.
"""

from __future__ import annotations

import logging

from wav2taste.encoders.base import AudioEncoder
from wav2taste.encoders.registry import (
    ENCODERS,
    build_encoder,
    list_encoders,
    register,
)

log = logging.getLogger(__name__)


def _try_import(module: str) -> None:
    try:
        __import__(module)
    except ImportError as e:
        log.warning("encoder module %s unavailable: %s", module, e)


# Built-in encoders. Wrap each import so a missing optional dep
# (e.g. omar_rq not installed) does not break the whole registry.
_try_import("wav2taste.encoders.mfcc")
_try_import("wav2taste.encoders.clap")
_try_import("wav2taste.encoders.mert")
_try_import("wav2taste.encoders.ast_encoder")
_try_import("wav2taste.encoders.encodec")
_try_import("wav2taste.encoders.vggish")
_try_import("wav2taste.encoders.hubert")
_try_import("wav2taste.encoders.panns")
_try_import("wav2taste.encoders.omar_rq")
# `mule` is the torch-native port (mule-torch package). The legacy TF/Keras
# encoder was removed in favour of this batched, ONNX-exportable one.
_try_import("wav2taste.encoders.mule_torch")

__all__ = ["AudioEncoder", "ENCODERS", "build_encoder", "list_encoders", "register"]
