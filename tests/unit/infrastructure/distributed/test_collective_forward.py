"""Which backends make a forward collective, and the vote that keeps the ranks in step."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.distributed.collective_forward import (
    has_collective_forward,
    wanted_by_any_rank,
)
from tests.utils.gloo_ranks import run_ranks


@pytest.mark.parametrize(
    "strategy, stage, collective",
    [("none", None, False), ("ddp", None, False), ("fsdp", None, True), ("deepspeed", 2, False), ("deepspeed", 3, True)],
)  # fmt: skip
def test_a_sharded_generator_gathers_in_every_forward(strategy, stage, collective) -> None:
    parallel = SimpleNamespace(strategy=strategy, deepspeed=SimpleNamespace(zero_stage=stage))
    assert has_collective_forward(SimpleNamespace(parallel=parallel)) is collective


def _episodes(rank: int, world: int) -> int:
    """Rank 0 needs two passes, rank 1 five."""
    need, passes = 2 + 3 * rank, 0
    while wanted_by_any_rank(passes < need, torch.device("cpu")):
        passes += 1
    return passes


def test_every_rank_makes_as_many_passes_as_the_longest() -> None:
    assert run_ranks(_episodes) == [5, 5]
