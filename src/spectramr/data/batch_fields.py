"""One tensor field off a collated batch dict or a ``TrainingBatch``.

``read_batch_field`` returns any non-``None`` value and, on a dict, resolves every coil-map
spelling first; :func:`batch_tensor` returns only a tensor, unwraps a TorchIO image dict and
reads a dict key as-is, so a conflicting coil alias elsewhere in the batch does not reach it.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.coil_map_names import COIL_MAP_ALIASES
from spectramr.core.native_extension import extension_for
from spectramr.data.batch_types import TrainingBatch

__all__ = ["batch_tensor"]


def batch_tensor(batch_data: Any, key: str) -> torch.Tensor | None:
    """``key`` off a collated dict or a ``TrainingBatch``, TorchIO wrapper removed."""
    if batch_data is None:
        return None
    if isinstance(batch_data, TrainingBatch):
        value = (batch_data.metadata or {}).get(key)
        if value is None and key in COIL_MAP_ALIASES:
            value = batch_data.coil_maps
        elif value is None and key == "mask":
            value = batch_data.mask
    else:
        get = getattr(batch_data, "get", None)
        value = get(key) if callable(get) else None
    if isinstance(value, dict):
        value = value.get("data")
    return value if isinstance(value, torch.Tensor) else None


#: Written on every item at the chain exit in ``half`` mode: the comma-joined keys held as pairs.
#: The crate owns the name, since its chain and device lift write and read it too.
PAIR_MARKER: str = extension_for("the half-mode pair marker", ("PAIR_MARKER",)).PAIR_MARKER
