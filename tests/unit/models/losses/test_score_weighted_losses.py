"""Registry losses equal the strategy formulas they replace, value and gradient."""

from __future__ import annotations

import torch

from spectramr.models.losses import score_weighted_losses  # noqa: F401
from spectramr.models.losses.registry import create_loss


def _assert_identical(new, old, *inputs: torch.Tensor) -> None:
    value_new, value_old = new(*inputs), old(*inputs)
    assert torch.equal(value_new, value_old)
    for g_new, g_old in zip(
        torch.autograd.grad(value_new, inputs), torch.autograd.grad(value_old, inputs), strict=True
    ):
        assert torch.equal(g_new, g_old)


def _rand(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).requires_grad_(True)


def test_weighted_mse() -> None:
    weight = torch.rand(3, 1, 1, 1) + 0.1
    target = _rand(3, 2, 8, 8, seed=1).detach()
    loss = create_loss("weighted_mse")
    _assert_identical(
        lambda x: loss(x, target, weight),
        lambda x: (weight * (x - target) ** 2).mean(),
        _rand(3, 2, 8, 8, seed=0),
    )


def test_fisher_quadratic_foreground() -> None:
    a = torch.randn(7, 3, 3)
    metric = a @ a.transpose(-1, -2)
    target = torch.randn(7, 3)
    foreground = torch.tensor([True, False, True, True, False, True, True])
    loss = create_loss("fisher_quadratic_foreground")

    def old(pred: torch.Tensor) -> torch.Tensor:
        diff = (pred - target).unsqueeze(-1)
        quad = (diff.transpose(-1, -2) @ metric @ diff).squeeze(-1).squeeze(-1)
        fg = foreground.to(quad.dtype)
        return (quad * fg).sum() / fg.sum().clamp_min(1.0)

    _assert_identical(
        lambda p: loss(p, target, metric=metric, foreground=foreground), old, _rand(7, 3, seed=2)
    )
