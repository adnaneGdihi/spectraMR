"""Registry losses equal the strategy formulas they replace, value and gradient."""

from __future__ import annotations

import torch

from spectramr.models.losses import geometry_strategy_losses  # noqa: F401
from spectramr.models.losses.registry import create_loss


def _assert_identical(new, old, *inputs: torch.Tensor) -> None:
    value_new, value_old = new(*inputs), old(*inputs)
    assert torch.equal(value_new, value_old)
    for g_new, g_old in zip(
        torch.autograd.grad(value_new, inputs), torch.autograd.grad(value_old, inputs), strict=True
    ):
        assert torch.equal(g_new, g_old)


def _rand(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(*shape, generator=gen)).requires_grad_(True)


def test_fisher_geodesic_sq() -> None:
    def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(((b - a) ** 2).sum(-1).clamp(min=0.0))

    loss = create_loss("fisher_geodesic_sq")
    _assert_identical(
        lambda a, b: loss(a, b, distance=distance),
        lambda a, b: (distance(a, b) ** 2).mean(),
        _rand(9, 3, seed=0),
        _rand(9, 3, seed=1),
    )


def test_beltrami_energy_and_trajectory_spacing() -> None:
    mu = torch.complex(torch.randn(2, 6, 6), torch.randn(2, 6, 6)).requires_grad_(True)
    _assert_identical(
        create_loss("beltrami_coefficient_energy"), lambda m: m.abs().pow(2).mean(), mu
    )
    _assert_identical(
        create_loss("trajectory_spacing_l1"),
        lambda p: (p.diff(dim=-1).abs().mean() + p.diff(dim=-2).abs().mean()) * 0.5,
        _rand(2, 6, 6, seed=2),
    )


def test_spherical_harmonic_penalties() -> None:
    weight = torch.arange(15.0).view(1, 15, 1, 1)
    smooth = create_loss("sh_laplace_beltrami")
    _assert_identical(
        lambda c: smooth(c, weight),
        lambda c: (weight * c.pow(2)).mean(),
        _rand(2, 15, 4, 4, seed=3),
    )
    _assert_identical(
        create_loss("sh_high_order_l1"),
        lambda c: c[:, 6:].abs().mean(),
        _rand(2, 15, 4, 4, seed=4),
    )


def test_trajectory_feasibility_overshoot() -> None:
    gmax, smax = 0.5, 0.8
    loss = create_loss("trajectory_feasibility_overshoot")

    def old(grad: torch.Tensor, slew: torch.Tensor) -> torch.Tensor:
        feas = torch.relu(grad.abs() / gmax - 1.0).pow(2).sum()
        feas = feas + torch.relu(slew.abs() / smax - 1.0).pow(2).sum()
        if slew.shape[1] >= 8:
            fft = torch.fft.rfft(slew / smax, dim=1)
            feas = feas + 0.1 * fft[:, fft.shape[1] // 3 :].abs().pow(2).mean()
        return feas

    def new(grad: torch.Tensor, slew: torch.Tensor) -> torch.Tensor:
        fft = torch.fft.rfft(slew / smax, dim=1) if slew.shape[1] >= 8 else None
        return loss(grad, slew, grad_max=gmax, slew_max=smax, slew_spectrum=fft)

    for samples in (6, 16):
        _assert_identical(new, old, _rand(2, samples + 1, 2, seed=5), _rand(2, samples, 2, seed=6))


def test_siren_laplacian_energy() -> None:
    _assert_identical(
        create_loss("siren_laplacian_energy"),
        lambda r, i: torch.mean(r**2 + i**2),
        _rand(50, seed=7),
        _rand(50, seed=8),
    )


def test_conformal_laplacian_residual() -> None:
    u = torch.rand(2, 1, 6, 6)
    loss = create_loss("conformal_laplacian_residual")
    _assert_identical(
        lambda a, b: loss(a, b, conformal_factor=u),
        lambda a, b: (a - torch.exp(-2.0 * u) * b).pow(2).mean(),
        _rand(2, 1, 6, 6, seed=9),
        _rand(2, 1, 6, 6, seed=10),
    )


def test_fisher_trace_penalty() -> None:
    loss = create_loss("fisher_trace_penalty")
    _assert_identical(
        lambda t: loss(t, beta=0.7, dim=13),
        lambda t: 0.7 * t / 13,
        _rand(1, seed=11).sum().detach().requires_grad_(True),
    )
