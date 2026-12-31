"""Every rank scores the statistics rank 0 saves, on the backends that do not broadcast them."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from spectramr.core.parallel_groups import DPLayout, activate_dp_layout
from spectramr.infrastructure.distributed.running_statistics import share_running_statistics
from tests.utils.gloo_ranks import run_ranks


def _means(rank: int, world: int) -> dict[str, float]:
    found = {}
    for backend in ("ddp", "fsdp", "deepspeed"):
        norm = nn.BatchNorm1d(1)
        norm.running_mean.fill_(rank)
        share_running_statistics(norm, SimpleNamespace(strategy=backend))
        found[backend] = float(norm.running_mean)
    return found


def test_only_the_backends_without_a_broadcast_are_helped() -> None:
    _, one = run_ranks(_means)
    assert one == {"ddp": 1.0, "fsdp": 0.0, "deepspeed": 0.0}


def _staged(rank: int, world: int) -> float:
    """Four ranks as two pipeline stages of two data replicas: ranks 0, 2 and ranks 1, 3."""
    groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
    stage = rank % 2
    activate_dp_layout(
        DPLayout(rank // 2, 2, groups[stage], stage, rank // 2 == 0, ("dp", "pp"), (2, 2))
    )
    norm = nn.BatchNorm1d(1)
    norm.running_mean.fill_(rank)
    share_running_statistics(norm, SimpleNamespace(strategy="fsdp"))
    return float(norm.running_mean)


def test_a_pipeline_stage_keeps_its_own_statistics() -> None:
    assert run_ranks(_staged, world=4) == [0.0, 1.0, 0.0, 1.0]


def test_a_single_process_keeps_its_own() -> None:
    norm = nn.BatchNorm1d(1)
    share_running_statistics(norm, SimpleNamespace(strategy="fsdp"))
    share_running_statistics(None, None)
    assert torch.equal(norm.running_mean, torch.zeros(1))
