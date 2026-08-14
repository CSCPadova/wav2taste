"""The inference path, with no weights and no network.

This is what `pip install wav2taste` has to give you, so it is what CI checks on a bare
runner: the registry populates, the decode → encode → head → dict path runs, and the
windowing is what downstream consumers are told it is.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import Tensor, nn

from wav2taste import TARGETS, build_encoder, list_encoders
from wav2taste.model import GatedFusionRegressor, TasteRegressor
from wav2taste.pretrained import DEFAULT_MAX_SECONDS, PRETRAINED, TasteModel


class SpyEncoder(nn.Module):
    """A stand-in encoder that records the batch it was handed.

    The windowing lives in ``TasteModel._embed``, not in any encoder, so a fake is enough
    to pin it — and it keeps this test free of downloads.
    """

    def __init__(self, sample_rate: int = 16000, dim: int = 8) -> None:
        super().__init__()
        self.batches: list[tuple[int, ...]] = []
        self._sr = sample_rate
        self._dim = dim

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def forward(self, waveform: Tensor) -> Tensor:
        self.batches.append(tuple(waveform.shape))
        return torch.zeros(waveform.shape[0], self._dim)


def write_wav(seconds: float, sample_rate: int = 16000) -> Path:
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    wav = (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(handle.name, wav, sample_rate)
    return Path(handle.name)


class SpyHead(nn.Module):
    """The minimum a single-encoder head has to expose."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, len(TARGETS))

    def forward_from_embedding(self, embedding: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(embedding))


def spy_model(**kwargs: object) -> tuple[TasteModel, SpyEncoder]:
    encoder = SpyEncoder()
    model = TasteModel(
        SpyHead(encoder.embedding_dim), {"spy": encoder}, list(TARGETS),
        kind="single", **kwargs,  # type: ignore[arg-type]
    )
    return model, encoder


# --- the registry --------------------------------------------------------------------------


def test_the_default_fusion_encoders_are_in_the_core() -> None:
    """`vggish+mule` is the advertised model, so a core install has to be able to build
    both of its encoders. If this fails, the README's first example needs an extra."""
    available = list_encoders()
    assert "vggish" in available
    assert "mule" in available
    assert "mfcc" in available


def test_a_missing_optional_encoder_does_not_break_the_registry() -> None:
    """Encoder modules are imported inside try/except so an absent extra removes that one
    encoder and leaves the rest. Whatever is registered must be buildable."""
    assert build_encoder("mfcc") is not None


def test_unknown_encoder_lists_the_registered_ones() -> None:
    with pytest.raises(KeyError, match="mfcc"):
        build_encoder("does-not-exist")


def test_pretrained_names_are_declared() -> None:
    assert "vggish+mule" in PRETRAINED


# --- the windowing, which downstream reports have to declare ---------------------------------


def test_a_short_clip_is_one_window() -> None:
    """At or under `max_seconds` the clip goes in whole — matching how the training cache
    was built, which is why the number is not negotiable here."""
    model, encoder = spy_model()
    model.predict(write_wav(10.0))
    assert encoder.batches == [(1, 10 * 16000)]


def test_a_long_clip_is_split_into_fixed_windows() -> None:
    """Over `max_seconds` the clip is cut into windows the encoder pools, then averaged."""
    model, encoder = spy_model()
    model.predict(write_wav(32.0))
    (batch,) = encoder.batches
    assert batch == (3, int(DEFAULT_MAX_SECONDS * 16000))


def test_the_last_window_is_zero_padded() -> None:
    """The tail is padded to a full window and then weighted like any other window in the
    mean. A 16 s clip therefore averages 15 s of audio with a window that is 1 s of audio
    and 14 s of silence.

    This is what the released heads were trained and cached against, so it is behaviour to
    document rather than to fix — but anything reporting these scores should say it.
    """
    model, encoder = spy_model()
    model.predict(write_wav(16.0))
    (batch,) = encoder.batches
    assert batch == (2, int(DEFAULT_MAX_SECONDS * 16000))


def test_max_seconds_is_configurable_but_defaults_to_the_cache() -> None:
    assert DEFAULT_MAX_SECONDS == 15.0
    model, encoder = spy_model(max_seconds=5.0)
    model.predict(write_wav(12.0))
    (batch,) = encoder.batches
    assert batch == (3, 5 * 16000)


# --- the whole path, on an encoder that needs no download ------------------------------------


def test_single_encoder_predicts_five_tastes_in_range() -> None:
    encoder = build_encoder("mfcc")
    head = TasteRegressor(encoder, hidden=32, n_outputs=len(TARGETS))
    model = TasteModel(head, {"mfcc": encoder}, list(TARGETS), kind="single")

    out = model.predict(write_wav(3.0, encoder.sample_rate))
    assert set(out) == set(TARGETS)
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_fusion_head_predicts_five_tastes_in_range() -> None:
    encoders = {"a": build_encoder("mfcc"), "b": build_encoder("mfcc")}
    head = GatedFusionRegressor(
        {name: enc.embedding_dim for name, enc in encoders.items()}, 32, 0.1, len(TARGETS)
    )
    model = TasteModel(head, encoders, list(TARGETS), kind="fusion")

    out = model.predict(write_wav(3.0, 22050))
    assert set(out) == set(TARGETS)
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_target_order_is_load_bearing() -> None:
    """The head's output columns follow TARGETS; a reordering here would silently relabel
    every released checkpoint."""
    assert TARGETS == ("sweet", "bitter", "salty", "sour", "spicy")


def test_stereo_is_downmixed() -> None:
    """Training decoded to mono, so inference has to as well — otherwise the same file
    scores differently depending on how it was saved."""
    model, encoder = spy_model()
    t = np.linspace(0, 4.0, 4 * 16000, endpoint=False)
    mono = (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(handle.name, np.stack([mono, mono], axis=1), 16000)

    model.predict(handle.name)
    assert encoder.batches == [(1, 4 * 16000)]


# --- with the released weights ---------------------------------------------------------------


@pytest.mark.weights
def test_the_released_fusion_head_loads_and_scores() -> None:
    """The advertised path, end to end. Needs the network on first run.

        pytest -m weights
    """
    from wav2taste import load_taste_model

    model = load_taste_model("vggish+mule", device="cpu")
    assert set(model.encoders) == {"vggish", "mule"}

    out = model.predict(write_wav(20.0))
    assert set(out) == set(TARGETS)
    assert all(0.0 <= v <= 1.0 for v in out.values())
