"""Cut one scored validation batch into one row per slice.

A batch of ``B > 1`` samples becomes ``B`` rows, each with its own identifiers and the values
that slice scored alone: the :class:`~spectramr.core.metrics.sample_scores.PerSampleValue`
the metrics computer returns under ``per_sample_scores``. A metric that carries no per-slice
values is batch-level (the training objective on a split drawn for the whole batch, a
column derived by arithmetic, a set metric such as FID): its cell is left empty in every
slice row and its name is listed in the row's ``batch_level`` column, never written as each
slice's value. A NaN batch value is a NaN for every slice, so it is written as such.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.metrics.sample_scores import PerSampleValue

__all__ = ["BATCH_LEVEL_COLUMN", "SampleRow", "slice_rows"]

#: The column naming a slice row's batch-level metrics, ``|``-joined.
BATCH_LEVEL_COLUMN = "batch_level"

#: ``(identifiers, metrics, batch-level names)`` of one slice.
SampleRow = tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]


def _identifier(value: Any, index: int, n: int) -> Any:
    """Sample ``index`` of a field ``batch_identifiers`` already checked holds ``n`` samples."""
    if isinstance(value, torch.Tensor):
        return value.reshape(n)[index : index + 1]
    if isinstance(value, (list, tuple)):
        return [value[index]]
    return value  # "" for an absent field


def slice_rows(
    n_samples: int, identifiers: Mapping[str, Any], metrics: Mapping[str, Any]
) -> list[SampleRow]:
    """The ``n_samples`` slice rows of one batch; tensors stay on their device.

    Raises:
        ValueError: a metric's per-slice values do not number ``n_samples``, so they cannot be
            matched to the identifiers.
    """
    per_slice: dict[str, torch.Tensor] = {}
    broadcast: dict[str, float] = {}
    batch_level: list[str] = []
    for name, value in metrics.items():
        if isinstance(value, PerSampleValue):
            if value.samples.numel() != n_samples:
                raise ValueError(
                    f"per-slice validation rows: {name!r} carries {value.samples.numel()} "
                    f"slice values for a batch of {n_samples} samples."
                )
            per_slice[name] = value.samples.detach().reshape(n_samples)
        elif isinstance(value, float) and math.isnan(value):
            broadcast[name] = math.nan
        else:
            batch_level.append(name)
    marked = tuple(batch_level)
    rows: list[SampleRow] = []
    for j in range(n_samples):
        ids = {k: _identifier(v, j, n_samples) for k, v in identifiers.items()}
        cells: dict[str, Any] = dict.fromkeys(batch_level, "")
        cells.update(broadcast)
        cells.update({name: values[j] for name, values in per_slice.items()})
        rows.append((ids, {name: cells[name] for name in metrics}, marked))
    return rows
