"""Buffers of replicated modules (batch-norm statistics) that no wrapper broadcasts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from torch import nn

from spectramr.core.parallel_groups import dp_group, dp_src_rank, dp_world_size
from spectramr.infrastructure.distributed.owned_modules import backend_of
from spectramr.infrastructure.distributed.tensor_broadcast import broadcast_tensors

__all__ = ["broadcast_buffers", "share_running_statistics"]


def broadcast_buffers(modules: Iterable[nn.Module]) -> None:
    """The first data rank's buffers on its data-parallel group: a rank of another pipeline stage
    holds other modules."""
    buffers = [buffer for module in modules for buffer in module.buffers()]
    broadcast_tensors(buffers, src=dp_src_rank(), group=dp_group())


def share_running_statistics(module: nn.Module | None, parallel: Any) -> None:
    """Before a validation pass, so every rank scores the network rank 0 will save.

    DDP does this in its forward. FSDP2 and DeepSpeed leave each rank its own statistics, and the
    reduced metrics would mix as many networks as there are ranks.
    """
    if module is None or backend_of(parallel) not in ("fsdp", "deepspeed"):
        return
    if dp_world_size() > 1:
        broadcast_buffers([module])
