"""Loops around a forward that every rank must enter together.

Under FSDP and ZeRO-3 a forward gathers the parameters from all ranks, so a loop whose length
depends on a rank's own data must run until the last rank is done.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from spectramr.config.schemas.validation import forward_is_collective

__all__ = ["has_collective_forward", "wanted_by_any_rank"]


def has_collective_forward(config: Any) -> bool:
    """Whether the run's generator gathers its parameters in every forward."""
    parallel = getattr(config, "parallel", None)
    if parallel is None:
        return False
    return forward_is_collective(
        parallel.strategy, getattr(getattr(parallel, "deepspeed", None), "zero_stage", None)
    )


def wanted_by_any_rank(wanted: bool, device: torch.device, group: Any | None = None) -> bool:
    """Whether any rank of ``group`` (None: the world, which a collective forward spans) says so;
    every rank must ask at the same point."""
    flag = torch.tensor([float(wanted)], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    return bool(flag.item())
