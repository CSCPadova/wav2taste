"""Decorator-based registry mapping name -> encoder class."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from wav2taste.encoders.base import AudioEncoder

E = TypeVar("E", bound=type[AudioEncoder])

ENCODERS: dict[str, type[AudioEncoder]] = {}


def register(name: str) -> Callable[[E], E]:
    """Class decorator: ``@register("clap")`` adds the class to ENCODERS."""

    def decorator(cls: E) -> E:
        if name in ENCODERS:
            raise ValueError(f"encoder name already registered: {name!r}")
        ENCODERS[name] = cls
        return cls

    return decorator


def list_encoders() -> list[str]:
    return sorted(ENCODERS)


def build_encoder(name: str, **kwargs: Any) -> AudioEncoder:
    """Instantiate the encoder registered under ``name``.

    Extra kwargs are forwarded to the encoder's constructor, so each
    encoder file is free to expose its own knobs (e.g. checkpoint id, layer).
    """
    if name not in ENCODERS:
        raise KeyError(
            f"unknown encoder {name!r}. registered: {list_encoders()}",
        )
    return ENCODERS[name](**kwargs)
