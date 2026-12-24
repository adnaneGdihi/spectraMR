"""SPEC-LIFECYCLE-001 X8: the declared compute budget of a training strategy.

A strategy declares a :class:`ComputeBudget` on ``StrategyCapabilities``; a declaration above the
16 GB hardware class is refused at construction, an analytic lower bound of the step's activation
memory above the declaration is refused at audit, and a measured peak above it is refused at the end
of the first completed epoch. ``memory_budget.DEFAULT_GPU_MEMORY_FRACTION`` (0.9) still caps what one
process may allocate: on a 16 GB card about 14.4 GB is usable, so the ceiling here is the card.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from spectramr.core.memory_budget import MemoryBudgetError

if TYPE_CHECKING:
    import torch

#: Decimal GB (1e9 bytes) of the smallest supported card (P100/V100 16 GB).
MEMORY_CEILING_GB = 16.0
#: float32 element size; the estimate is a lower bound, so a wider activation only raises it.
BYTES_PER_ELEMENT = 4


def check_declared_budget(peak_memory_gb: float | None) -> None:
    """Raise when a declared peak exceeds :data:`MEMORY_CEILING_GB`, is not finite or is <= 0.

    ``None`` means undeclared and passes. Cost class: host-side, once per declaration.
    """
    if peak_memory_gb is None:
        return
    if isinstance(peak_memory_gb, bool) or not math.isfinite(peak_memory_gb) or peak_memory_gb <= 0:
        raise ValueError(f"peak_memory_gb must be a finite positive number, got {peak_memory_gb!r}")
    if peak_memory_gb > MEMORY_CEILING_GB:
        raise ValueError(
            f"peak_memory_gb={peak_memory_gb:g} exceeds the {MEMORY_CEILING_GB:g} GB hardware "
            "ceiling (V100/P100 16 GB)"
        )


@dataclass(frozen=True)
class ComputeBudget:
    """What a strategy declares about its per-step memory.

    ``peak_memory_gb``: the most one training step may allocate. ``activation_graphs_path``: dotted
    config path to the number of forward graphs kept alive until backward (``None`` is one).
    ``activation_expansion``: activation bytes per input byte, at least 1 (the input alone).
    """

    peak_memory_gb: float = MEMORY_CEILING_GB
    activation_graphs_path: str | None = None
    activation_expansion: float = 1.0

    def __post_init__(self) -> None:
        check_declared_budget(self.peak_memory_gb)
        if not math.isfinite(self.activation_expansion) or self.activation_expansion < 1.0:
            raise ValueError(
                f"activation_expansion must be a finite number >= 1, got {self.activation_expansion!r}"
            )


def estimate_step_gb(
    batch: int, channels: int, voxels: int, *, graphs: int = 1, expansion: float = 1.0
) -> float:
    """Lower bound of one step's activation memory in decimal GB, from declared shapes alone.

    ``graphs`` forward graphs of a ``batch x channels x voxels`` input, each at least ``expansion``
    times the input bytes. No allocation. Cost class: host-side arithmetic, once at audit.
    """
    return batch * channels * voxels * BYTES_PER_ELEMENT * expansion * graphs / 1e9


def _lookup(config: Mapping[str, Any], dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def estimate_for_config(budget: ComputeBudget, config: Mapping[str, Any]) -> tuple[float | None, str]:
    """``(lower bound in GB, why)``; the bound is ``None`` when the config declares no shape.

    Reads ``data.loader.batch_size``, ``data.sampling.patch_size`` (a tuple) and
    ``model.in_channels``; ``auto`` or absent patch sizes name no shape, and the reason says so.
    """
    batch = _positive_int(_lookup(config, "data.loader.batch_size"))
    channels = _positive_int(_lookup(config, "model.in_channels"))
    patch = _lookup(config, "data.sampling.patch_size")
    if not isinstance(patch, (list, tuple)) or not all(_positive_int(p) for p in patch) or not patch:
        return None, f"data.sampling.patch_size={patch!r} declares no shape"
    if batch is None or channels is None:
        return None, "data.loader.batch_size or model.in_channels is not a positive int"
    graphs = 1
    if budget.activation_graphs_path is not None:
        declared_graphs = _positive_int(_lookup(config, budget.activation_graphs_path))
        if declared_graphs is None:
            return None, f"{budget.activation_graphs_path} is not declared"
        graphs = declared_graphs
    voxels = math.prod(patch)
    gb = estimate_step_gb(
        batch, channels, voxels, graphs=graphs, expansion=budget.activation_expansion
    )
    return gb, f"batch {batch} x channels {channels} x patch {tuple(patch)} x graphs {graphs}"


def read_peak_memory_gb(device: torch.device) -> float | None:
    """Peak allocated device memory in decimal GB; ``None`` without memory counters. No sync.

    Cost class: host-side, once per run (end of the first completed epoch).
    """
    from spectramr.core.device_backend import memory_backend

    backend = memory_backend(device)
    if backend is None:
        return None
    return float(backend.max_memory_allocated(device)) / 1e9


def refuse_measured_peak(declared_gb: float, measured_gb: float) -> None:
    """Raise :class:`MemoryBudgetError` when ``measured_gb`` exceeds ``declared_gb``."""
    if measured_gb > declared_gb:
        raise MemoryBudgetError(
            f"measured peak {measured_gb:.2f} GB exceeds the declared compute budget "
            f"{declared_gb:g} GB"
        )


def enforce_after_epoch0(declared_gb: float | None, device: torch.device) -> None:
    """The epoch-end hook body: read the peak and refuse it when over the declaration."""
    if declared_gb is None:
        return
    measured = read_peak_memory_gb(device)
    if measured is not None:
        refuse_measured_peak(declared_gb, measured)


__all__ = [
    "BYTES_PER_ELEMENT",
    "MEMORY_CEILING_GB",
    "ComputeBudget",
    "MemoryBudgetError",
    "check_declared_budget",
    "enforce_after_epoch0",
    "estimate_for_config",
    "estimate_step_gb",
    "read_peak_memory_gb",
    "refuse_measured_peak",
]
