"""The library's own refusal of a value of ``data.scanner_twin``, under the name of the setting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.core.native_extension import extension_submodule

__all__ = ["ask"]


def ask[T](key: str, module: str, names: tuple[str, ...], call: Callable[[Any], T]) -> T:
    """``call`` of ``spectramr_io.<module>``, which must have ``names``; its ``ValueError`` names ``key``."""
    library = extension_submodule(f"data.{key}", module, names)
    try:
        return call(library)
    except ValueError as exc:
        raise ValueError(f"{key}: {exc}") from exc
