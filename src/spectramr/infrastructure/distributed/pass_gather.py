"""What each data-parallel rank counted in a validation pass, brought together at its end.

Every rank of the data group must call these the same number of times, one that counted nothing
included. With one process they return the local value.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from spectramr.core.parallel_groups import dp_group, dp_world_size

__all__ = ["gather_over_data_ranks", "sum_over_data_ranks"]


def gather_over_data_ranks(value: Any) -> list[Any]:
    """``value`` of every data-parallel rank, in rank order."""
    if not (dist.is_available() and dist.is_initialized()) or dp_world_size() == 1:
        return [value]
    gathered: list[Any] = [None] * dp_world_size()
    dist.all_gather_object(gathered, value, group=dp_group())
    return gathered


def sum_over_data_ranks(counts: Mapping[str, torch.Tensor]) -> dict[str, list[float]]:
    """Each named vector of counts summed over the ranks; a rank may lack a name.

    A pass that every rank scores in full counts each voxel once per rank, so only ratios of these
    sums are meaningful.
    """
    total: dict[str, list[float]] = {}
    for held in gather_over_data_ranks({name: c.tolist() for name, c in counts.items()}):
        for name, row in held.items():
            total[name] = (
                [a + b for a, b in zip(total[name], row, strict=True)] if name in total else row
            )
    return total
