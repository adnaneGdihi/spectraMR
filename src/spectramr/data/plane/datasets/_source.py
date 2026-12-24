"""A plane shell's two calls into ``DatasetIndex``, each under its source's kind and picking option."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from spectramr.data.plane._native import native
from spectramr.data.staging.plane_sources import PlaneSource


def dataset_index(source: PlaneSource, entries: Any, options: Iterable[tuple[str, Any]]) -> Any:
    """The Rust index of ``entries`` under ``source``."""
    return native.DatasetIndex(source.kind, entries, source.options(options))


def refuse(source: PlaneSource, options: list[tuple[str, Any]]) -> None:
    """Raise for the first of ``options`` that ``source``'s member plans; nothing given, nothing
    to refuse."""
    if options:
        native.DatasetIndex.refuse(source.kind, source.options(options))
