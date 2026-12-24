"""Format name to native encoder: the one dispatch behind the plane ``WriterService``.

An encoder writes one payload to ``path``, published through ``core/publish.rs``. There is one
encoder per format and no backend, and a format is one Rust lists (``core/publish.rs``
``FORMATS``, read through ``plane_table()``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.data.plane._native import native

Encoder = Callable[..., None]

_ENCODERS: dict[str, Encoder] = {}


def register_writer(fmt: str) -> Callable[[Encoder], Encoder]:
    """Register ``fn(path, payload, **options)`` as the encoder of ``fmt``."""

    def add(fn: Encoder) -> Encoder:
        listed = native.plane_table()["writer"]
        if fmt not in listed:
            raise ValueError(f"writer format {fmt!r} is not one Rust lists: {sorted(listed)}")
        if fmt in _ENCODERS:
            raise ValueError(f"writer format {fmt!r} already has an encoder")
        _ENCODERS[fmt] = fn
        return fn

    return add


def encoder_for(fmt: str) -> Encoder:
    """The encoder of ``fmt``."""
    fn = _ENCODERS.get(fmt)
    if fn is None:
        raise ValueError(f"unknown writer format {fmt!r}; registered: {sorted(_ENCODERS)}")
    return fn


def writer_formats() -> dict[str, Any]:
    """Each registered format -> the backends that encode it (``native`` only)."""
    return {fmt: ["native"] for fmt in sorted(_ENCODERS)}


__all__ = ["Encoder", "encoder_for", "register_writer", "writer_formats"]
