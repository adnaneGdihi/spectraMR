"""One rank's tensors on every rank of a group, in as few collectives as their dtypes allow."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist

__all__ = ["broadcast_tensors"]

#: Bytes of one flat buffer, DDP's own bound for its start-up broadcast.
_BUCKET_BYTES = 250 * 1024 * 1024


def _buckets(tensors: Iterable[torch.Tensor]) -> Iterable[list[torch.Tensor]]:
    open_buckets: dict[tuple[torch.dtype, torch.device], tuple[int, list[torch.Tensor]]] = {}
    for tensor in tensors:
        if not tensor.numel():
            continue
        key, size = (tensor.dtype, tensor.device), tensor.numel() * tensor.element_size()
        held, bucket = open_buckets.get(key, (0, []))
        if bucket and held + size > _BUCKET_BYTES:
            yield bucket
            held, bucket = 0, []
        open_buckets[key] = (held + size, [*bucket, tensor])
    for _, bucket in open_buckets.values():
        yield bucket


def broadcast_tensors(
    tensors: Iterable[torch.Tensor], *, src: int = 0, group: Any | None = None
) -> None:
    """Overwrite ``tensors`` with those of global rank ``src``, in place, in every rank of ``group``
    (None: the world). Every rank passes tensors of the same shapes in the same order.

    ``.data`` is written, so a pending backward through a tensor stays valid.
    """
    for bucket in _buckets(t.data for t in tensors):
        flat = torch._utils._flatten_dense_tensors(bucket)
        dist.broadcast(flat, src=src, group=group)
        for tensor, sent in zip(
            bucket, torch._utils._unflatten_dense_tensors(flat, bucket), strict=True
        ):
            tensor.copy_(sent)
