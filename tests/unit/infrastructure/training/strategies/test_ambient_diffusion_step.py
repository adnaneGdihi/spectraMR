"""``ambient_diffusion_step`` holds the step bodies the Ambient strategy delegates to."""

import torch

from spectramr.infrastructure.training.strategies.ambient_diffusion_step import (
    ambient_diffusion_step,
)


def test_the_returned_x_t_is_what_the_network_was_fed() -> None:
    fed = []
    eps, x0, x_t = ambient_diffusion_step(
        lambda x, t: fed.append(x) or x,
        lambda x, t, e: x - e,
        lambda x, t, n: x + n,
        torch.ones(1, 2, 2, 2),
        torch.zeros(1),
        torch.ones(1, 2, 2, 2),
    )
    assert fed[0] is x_t and eps is x_t
    assert torch.equal(x0, torch.zeros_like(x_t))
