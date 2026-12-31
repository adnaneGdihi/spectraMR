"""Each value equals the inline formula the strategies used."""

import torch

from spectramr.core.metrics.registry import shared_metric

CPU = torch.device("cpu")


def _pair(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)


def test_mae_and_signed_bias_of_a_shift() -> None:
    model, twin = _pair(6)
    diff = model - twin
    assert torch.equal(shared_metric("mae", CPU)(model, twin), diff.abs().mean())
    assert torch.equal(shared_metric("mean_signed_error", CPU)(model, twin), diff.mean())
    assert float(shared_metric("mean_signed_error", CPU)(twin + 2.0, twin)) > 1.999


def test_gain_error_and_standard_deviation() -> None:
    measured = torch.tensor(1.25)
    error = shared_metric("signed_relative_gain_error", CPU)
    assert torch.equal(error(measured, 0.5), measured / 0.5 - 1.0)
    gain, _ = _pair(3, 5)
    std = shared_metric("value_standard_deviation", CPU)
    assert torch.equal(std(gain, gain), gain.std())


def test_endpoint_distance_matches_the_inline_formula() -> None:
    a, b = _pair(2, 3, 5, 2)
    old = (a[..., -1, :] - b[..., -1, :]).norm(dim=-1).mean()
    assert torch.equal(shared_metric("trajectory_endpoint_distance", CPU)(a, b), old)


def test_lumen_velocity_rmse_with_one_phase_for_all() -> None:
    err, _ = _pair(2, 3, 4, 6, 6)
    vessel = torch.zeros(2, 1, 1, 6, 6)
    vessel[..., 2:4, 2:4] = 1.0
    each = err.shape[1] * (err.shape[2] // vessel.shape[2])
    old = ((err.pow(2) * vessel).sum() / (vessel.sum() * each)).sqrt()
    rmse = shared_metric("lumen_velocity_rmse", CPU)
    assert torch.equal(rmse(err, vessel), old)
    assert torch.isnan(rmse(err, torch.zeros_like(vessel)))


def test_displacement_rmse_reuses_rmse() -> None:
    est, true = _pair(2, 40)
    old = (est - true).pow(2).mean().sqrt()
    assert torch.equal(shared_metric("rmse", CPU)(est, true), old)
