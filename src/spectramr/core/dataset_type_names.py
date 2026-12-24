"""Read-only view of the registered ``dataset_type`` names, for layers that may not import ``data/``.

``config/`` validates ``data.dataset_type`` at schema construction but sits inward of
``data/``, so it cannot import ``DATASET_REGISTRY``. The registry module binds itself here
when it is first imported; this module keeps a reference to that mapping, never a copy, so
``DATASET_REGISTRY`` stays the one owner of which names exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["bind_dataset_type_source", "registered_dataset_types"]

_source: Mapping[str, Any] | None = None


def bind_dataset_type_source(registry: Mapping[str, Any]) -> None:
    """Point the view at the live dataset registry (called once, by the registry module)."""
    global _source
    _source = registry


def registered_dataset_types() -> frozenset[str]:
    """Names currently registered; empty until the registry module has been imported."""
    return frozenset(_source) if _source is not None else frozenset()
