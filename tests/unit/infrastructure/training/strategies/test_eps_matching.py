"""The shared noising of the image-diffusion strategies: draw order, level and graded pair."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.eps_matching import (
    make_alphas_cumprod,
    noised,
    q_sample,
)


def test_noised_draws_t_before_the_noise_and_applies_both() -> None:
    """Swapping the two draws would change every seeded run of the arms that share it."""
    x0, acp = torch.rand(4, 1, 8, 8), make_alphas_cumprod(100)
    torch.manual_seed(0)
    t = torch.randint(0, 100, (4,))
    noise = torch.randn_like(x0)
    torch.manual_seed(0)
    x_t, drawn_t, drawn_noise = noised(x0, acp)
    assert torch.equal(drawn_t, t) and torch.equal(drawn_noise, noise)
    assert torch.equal(x_t, q_sample(x0, t, noise, acp))


def test_an_unknown_schedule_raises() -> None:
    with pytest.raises(ValueError, match="Unknown beta schedule"):
        make_alphas_cumprod(10, "quadratic")
