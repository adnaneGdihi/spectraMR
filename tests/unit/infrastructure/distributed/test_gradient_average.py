"""Gradients averaged over the ranks, complex and real ones apart."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.infrastructure.distributed.gradient_average import average_gradients
from tests.utils.gloo_ranks import run_ranks


def _mean(rank: int, world: int) -> list[torch.Tensor | None]:
    real, unused = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(1))
    turned = nn.Parameter(torch.zeros(2, dtype=torch.complex64))
    real.grad = torch.full((2,), float(rank))
    turned.grad = torch.full((2,), complex(0, 2 * rank), dtype=torch.complex64)
    average_gradients([real, unused, turned], None)
    return [real.grad, unused.grad, turned.grad]


def test_the_mean_of_every_dtype_and_nothing_for_an_unused_parameter() -> None:
    for real, unused, turned in run_ranks(_mean):
        assert torch.equal(real, torch.full((2,), 0.5)) and unused is None
        assert torch.equal(turned, torch.full((2,), 1j, dtype=torch.complex64))
