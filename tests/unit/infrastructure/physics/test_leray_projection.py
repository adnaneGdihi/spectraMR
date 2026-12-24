"""soft_leray_projection: the minimiser of weight*||div v||^2 + ||v - v0||^2 on the metric's divergence."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.leray_projection import soft_leray_projection

SPACING = [2.0, 1.0, 1.5]
SHAPE = (1, 3, 2, 8, 10, 12)  # [B, comp, T, X, H, W]


def _div(v: torch.Tensor, spacing: list[float] = SPACING) -> torch.Tensor:
    """The flow metrics' divergence: ``torch.gradient``, one-sided at the faces."""
    axes = (v.ndim - 3, v.ndim - 2, v.ndim - 1)
    return sum(torch.gradient(v[:, j], dim=axes[j] - 1)[0] / spacing[j] for j in range(3))


def _field(seed: int = 0) -> torch.Tensor:
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed))


def _objective(
    v: torch.Tensor, v0: torch.Tensor, weight: float, spacing: list[float] = SPACING
) -> torch.Tensor:
    return weight * _div(v, spacing).pow(2).sum() + (v - v0).pow(2).sum()


def test_the_output_is_the_stationary_point_of_the_objective() -> None:
    v0, weight = _field(), 3.0
    v = soft_leray_projection(v0, SPACING, weight).double().requires_grad_(True)
    (grad,) = torch.autograd.grad(_objective(v, v0.double(), weight), v)
    assert grad.abs().max() < 1e-3


def test_a_large_weight_removes_most_of_the_divergence() -> None:
    v0 = _field(1)
    v = soft_leray_projection(v0, SPACING, 1e3)
    assert _div(v).norm() < 0.05 * _div(v0).norm()


def test_a_vanishing_weight_is_the_identity() -> None:
    v0 = _field(2)
    assert torch.allclose(soft_leray_projection(v0, SPACING, 1e-9), v0, atol=1e-5)


def test_a_uniform_flow_through_the_faces_is_unchanged() -> None:
    v = torch.zeros(SHAPE)
    v[:, 0] = 1.0  # enters one X face and leaves the other: no divergence for the metric
    assert _div(v).abs().max() == 0
    assert torch.allclose(soft_leray_projection(v, SPACING, 100.0), v, atol=1e-5)


def test_projecting_a_field_the_metric_calls_nearly_divergence_free_does_not_raise_its_divergence() -> (
    None
):
    x = torch.linspace(0, 1, SHAPE[3]).view(-1, 1, 1)
    v = torch.zeros(SHAPE)
    v[:, 0] = 1.0 + 0.2 * x  # a ramp along the flow: small, one-sided-visible divergence
    out = soft_leray_projection(v, SPACING, 100.0)
    assert _div(out).norm() <= _div(v).norm() + 1e-6


@pytest.mark.parametrize("weight", [0.5, 5.0, 500.0])
def test_noise_on_a_divergence_free_field_shrinks_in_the_divergence_part(weight: float) -> None:
    clean = torch.zeros(SHAPE)
    clean[:, 0] = 1.0
    noise = 0.3 * _field(5)
    out = soft_leray_projection(clean + noise, SPACING, weight)
    assert (out - clean).norm() < noise.norm()


@pytest.mark.parametrize(
    ("velocity", "weight"),
    [
        (torch.zeros(1, 2, 4, 4, 4), 1.0),  # two components: through-plane data
        (torch.zeros(1, 3, 4, 4), 1.0),  # two spatial axes
        (torch.zeros(1, 3, 4, 4, 4), 0.0),
        (torch.zeros(1, 3, 4, 4, 4), -1.0),
    ],
)
def test_an_undefined_divergence_or_weight_raises(velocity: torch.Tensor, weight: float) -> None:
    with pytest.raises(ValueError):
        soft_leray_projection(velocity, SPACING, weight)


def test_a_stiff_weight_on_fine_voxels_still_reaches_its_residual() -> None:
    spacing, weight = [1.5, 0.7, 0.7], 1000.0
    v0 = _field(6).double()
    v = soft_leray_projection(v0.float(), spacing, weight).double().requires_grad_(True)
    (grad,) = torch.autograd.grad(_objective(v, v0, weight, spacing), v)
    assert (grad / 2).norm() / v0.norm() <= 1e-3


def test_the_step_count_follows_the_condition_bound_and_the_cap_raises() -> None:
    from spectramr.infrastructure.physics.leray_projection import MAX_CG_STEPS, cg_steps

    assert cg_steps(100.0, [2.0, 2.0, 2.0]) < cg_steps(1000.0, [2.0, 2.0, 2.0]) <= MAX_CG_STEPS
    with pytest.raises(ValueError, match=r"weight_mm2=1000000\.0.*cap of 2000"):
        soft_leray_projection(_field(7), [0.5, 0.5, 0.5], 1e6)
