"""Rank 0's tensors reach every rank, whatever their dtype, and in few collectives."""

from __future__ import annotations

import torch
import torch.distributed as dist

from spectramr.infrastructure.distributed import tensor_broadcast
from tests.utils.gloo_ranks import run_ranks


def _tensors(rank: int) -> list[torch.Tensor]:
    r = float(rank)
    return [
        torch.full((2, 3), r),
        torch.tensor(rank),
        torch.full((3,), complex(1.0, r)),
        torch.tensor([rank == 0, True]),
        torch.full((4, 2), r).t(),  # not contiguous
        torch.empty(0),
        torch.tensor(r),
    ]


def _run(rank: int, world: int, bucket: int) -> tuple[list[torch.Tensor], int]:
    tensor_broadcast._BUCKET_BYTES = bucket
    calls, plain = [], dist.broadcast
    dist.broadcast = lambda *a, **k: (calls.append(1), plain(*a, **k))[1]
    tensors = _tensors(rank)
    tensor_broadcast.broadcast_tensors(tensors)
    return tensors, len(calls)


def test_every_rank_holds_rank_zeros_tensors() -> None:
    for bucket, collectives in ((1 << 20, 4), (1, 6)):
        for tensors, calls in run_ranks(_run, bucket):
            assert all(torch.equal(a, b) for a, b in zip(tensors, _tensors(0), strict=True))
            assert calls == collectives
