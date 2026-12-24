"""Rules of ``classical_recon.requirements_met`` for a method that solves a whole volume."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["volume_defects"]


def volume_defects(settings: Any, meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """One scored volume per batch, fed whole."""
    method, out = meta["name"], []
    # Validation folds depth into the batch before scoring: two volumes would share one mean.
    if settings.validation is not None and (size := settings.validation.loader.batch_size) != 1:
        key = "validation.loader.batch_size"
        out.append((key, f"{method} is scored one volume per batch: set {key}: 1, not {size}."))
    if settings.validation is not None and settings.validation.per_batch_rows:
        key = "validation.per_batch_rows"
        out.append((key, f"{method} solves volumes and {key} feeds slices one by one: set false."))
    return out
