import torch

from spectramr.infrastructure.training.strategies import generative_refiner_strategy as strategy
from spectramr.infrastructure.training.strategies.generative_refiner_sampler import (
    ForwardOp,
    refiner_sample,
)
from tests.utils.host_reads import host_reads


def test_strategy_uses_the_moved_sampler() -> None:
    assert strategy.refiner_sample is refiner_sample
    assert strategy.ForwardOp is ForwardOp


def test_the_sampler_reads_the_schedule_once_not_per_step() -> None:
    y, acp = torch.rand(1, 1, 8, 8), torch.linspace(0.99, 0.01, 40)

    def run(n: int) -> int:
        return host_reads(
            lambda: refiner_sample(
                lambda x, **_: 0.1 * x,
                y,
                torch.tensor([7.0]),
                alphas_cumprod=acp,
                forward_op=lambda x0, _kw: x0,
                n_steps=n,
            )
        )

    assert run(12) == run(3)


def test_the_unguided_chain_builds_no_graph_and_skips_the_operator() -> None:
    seen: list[bool] = []

    def net(x: torch.Tensor, **_: object) -> torch.Tensor:
        seen.append(x.requires_grad or torch.is_grad_enabled())
        return 0.1 * x

    def forward_op(x0: torch.Tensor, _kw: object) -> torch.Tensor:
        raise AssertionError("guidance_weight=0 never reads the measurement")

    refiner_sample(
        net,
        torch.rand(1, 1, 8, 8),
        torch.tensor([7.0]),
        alphas_cumprod=torch.linspace(0.99, 0.01, 40),
        forward_op=forward_op,
        n_steps=3,
        guidance_weight=0.0,
    )
    assert seen == [False] * 3
