"""SPEC-LIFECYCLE-001 X8: the compute budget an arm declares in its config.

The budget is ``optimization.memory.peak_budget_gb``; unset means no budget. When set, an analytic
lower bound of the step's activation memory above it is refused at audit, and a measured peak above
it is refused at the end of the first completed epoch. A strategy declares only what the estimate
needs (:class:`ComputeBudget`), never a limit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from spectramr.core.memory_budget import MemoryBudgetError

if TYPE_CHECKING:
    import torch

#: float32 element size; the estimate is a lower bound, so a wider activation only raises it.
BYTES_PER_ELEMENT = 4


@dataclass(frozen=True)
class ComputeBudget:
    """What a strategy declares about how its per-step memory scales.

    ``activation_graphs_path``: dotted config path to the number of forward graphs kept alive until
    backward (``None`` is one). ``activation_expansion``: activation bytes per input byte, at least 1.
    """

    activation_graphs_path: str | None = None
    activation_expansion: float = 1.0

    def __post_init__(self) -> None:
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


def lookup_dotted(config: Mapping[str, Any], dotted: str) -> Any:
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
    batch = _positive_int(lookup_dotted(config, "data.loader.batch_size"))
    channels = _positive_int(lookup_dotted(config, "model.in_channels"))
    patch = lookup_dotted(config, "data.sampling.patch_size")
    if not isinstance(patch, (list, tuple)) or not all(_positive_int(p) for p in patch) or not patch:
        return None, f"data.sampling.patch_size={patch!r} declares no shape"
    if batch is None or channels is None:
        return None, "data.loader.batch_size or model.in_channels is not a positive int"
    graphs = 1
    if budget.activation_graphs_path is not None:
        declared_graphs = _positive_int(lookup_dotted(config, budget.activation_graphs_path))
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
            f"measured peak {measured_gb:.2f} GB exceeds "
            f"optimization.memory.peak_budget_gb={declared_gb:g}"
        )


def enforce_after_epoch0(declared_gb: float | None, device: torch.device) -> None:
    """The epoch-end hook body: read the peak and refuse it when over the budget."""
    if declared_gb is None:
        return
    measured = read_peak_memory_gb(device)
    if measured is not None:
        refuse_measured_peak(declared_gb, measured)


__all__ = [
    "BYTES_PER_ELEMENT",
    "ComputeBudget",
    "MemoryBudgetError",
    "enforce_after_epoch0",
    "estimate_for_config",
    "estimate_step_gb",
    "lookup_dotted",
    "read_peak_memory_gb",
    "refuse_measured_peak",
]
