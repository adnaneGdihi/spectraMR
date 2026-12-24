"""Model-parallel peers must enter the split model with the same input.

Each peer computes one part of one sample. If they hold different samples, masks or noise the
parts belong to different inputs: nothing fails and the output is wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


def peers_agree(tensors: Sequence[Any], group: Any) -> bool:
    """Whether the floating-point or complex ``tensors`` are the same on every rank of ``group``."""
    held = [torch.view_as_real(t) if t.is_complex() else t for t in tensors if torch.is_tensor(t)]
    held = [t.detach().double() for t in held if t.is_floating_point()]
    if not held:
        return True
    stats = torch.stack([s for t in held for s in (t.sum(), t.square().sum())])
    lo, hi = stats.clone(), stats.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
    return torch.allclose(lo, hi, rtol=1e-5, atol=1e-8)


def check_first_input(module: nn.Module, group: Any, axis: str) -> None:
    """Compare ``module``'s input across ``group`` on its first forward; raise on every peer."""

    def check(_module: nn.Module, args: tuple) -> None:
        handle.remove()
        if not peers_agree(args, group):
            raise RuntimeError(
                f"{axis}-parallel ranks entered the split model with different inputs. They must "
                "draw the same batch, masks, timesteps and noise: key every random stream by "
                "data-parallel rank (core.parallel_groups.dp_rank), not global rank."
            )

    handle = module.register_forward_pre_hook(check)


__all__ = ["check_first_input", "peers_agree"]
