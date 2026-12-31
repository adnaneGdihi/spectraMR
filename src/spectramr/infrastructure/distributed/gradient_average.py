"""The mean of replicated gradients over a process group, for parameters no wrapper reduces."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist

__all__ = ["average_gradients"]


def average_gradients(params: Iterable[torch.nn.Parameter], group: Any | None) -> None:
    """Replace each gradient by its mean over ``group`` (None: every rank), one flat reduce per dtype.

    Every rank must hold gradients for the same parameters. A flat buffer has one dtype:
    flattening complex and real gradients together would promote the real ones to complex and drop
    the imaginary parts on the way back.
    """
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
    size = dist.get_world_size(group)
    for grads in by_dtype.values():
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, group=group)
        flat.div_(size)
        for grad, synced in zip(
            grads, torch._utils._unflatten_dense_tensors(flat, grads), strict=True
        ):
            grad.copy_(synced)
