"""The port by which ``data/`` loads frozen weights; ``bootstrap`` binds the infrastructure loader."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["bind_frozen_loader", "frozen_loader"]

_LOADER: list[Callable[..., Any]] = []


def bind_frozen_loader(loader: Callable[..., Any]) -> None:
    _LOADER[:] = [loader]


def frozen_loader() -> Callable[..., Any]:
    """The bound ``load_frozen``; raises when no composition root bound one."""
    if not _LOADER:
        raise RuntimeError(
            "no frozen-weights loader is bound: build the run through spectramr.bootstrap"
        )
    return _LOADER[0]
