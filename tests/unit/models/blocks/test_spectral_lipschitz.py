r"""Unit tests for the spectral-norm Lipschitz certificate utilities (LCAH core).

Targets ``spectramr.models.blocks.spectral_lipschitz``.

The composed bound is a product of per-layer operator norms; the extrapolation radius
is zero at a training point (consistency) and grows linearly with distance.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

pytestmark = pytest.mark.unit


def test_layer_spectral_norm_matches_matrix_2norm() -> None:
    from spectramr.models.blocks.spectral_lipschitz import layer_spectral_norm

    torch.manual_seed(0)
    layer = nn.Linear(5, 3, bias=True)
    sigma = layer_spectral_norm(layer)
    expected = torch.linalg.matrix_norm(layer.weight.detach(), ord=2).item()
    assert sigma == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("groups", [1, 2])
def test_conv_norm_bounds_the_operator_not_the_reshaped_kernel(groups: int) -> None:
    from spectramr.models.blocks.spectral_lipschitz import layer_spectral_norm

    torch.manual_seed(0)
    layer = nn.Conv2d(2, 4, 3, padding=1, groups=groups, bias=False)
    with torch.no_grad():
        layer.weight.copy_(1.0 + 0.1 * layer.weight)
        x = torch.randn(1, 2, 24, 24)
        for _ in range(60):  # power iteration on the operator itself
            x = nn.functional.conv_transpose2d(layer(x), layer.weight, padding=1, groups=groups)
            x = x / x.norm()
        observed = float(layer(x).norm())
    sigma = layer_spectral_norm(layer)
    assert float(torch.linalg.matrix_norm(layer.weight.detach().flatten(1), ord=2)) < observed
    assert observed <= sigma <= 1.3 * observed


def test_spectral_norm_product_bounds_empirical_lipschitz() -> None:
    from spectramr.models.blocks.spectral_lipschitz import spectral_norm_product

    torch.manual_seed(1)
    mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    lip = spectral_norm_product(mlp)

    max_ratio = 0.0
    with torch.no_grad():
        for _ in range(200):
            a, b = torch.randn(4), torch.randn(4)
            ratio = (mlp(a) - mlp(b)).norm() / (a - b).norm().clamp_min(1e-6)
            max_ratio = max(max_ratio, float(ratio))
    assert max_ratio <= lip + 1e-4, f"empirical {max_ratio:.3f} exceeds bound {lip:.3f}"


def test_extrapolation_radius_zero_at_training_point() -> None:
    from spectramr.models.blocks.spectral_lipschitz import extrapolation_radius

    phi_train = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    radius = extrapolation_radius(2.0, torch.tensor([3.0, 4.0]), phi_train)
    assert float(radius) == pytest.approx(0.0, abs=1e-6)


def test_extrapolation_radius_grows_linearly_with_distance() -> None:
    from spectramr.models.blocks.spectral_lipschitz import extrapolation_radius

    phi_train = torch.tensor([[0.0, 0.0]])
    r1 = extrapolation_radius(3.0, torch.tensor([1.0, 0.0]), phi_train)
    r2 = extrapolation_radius(3.0, torch.tensor([2.0, 0.0]), phi_train)
    assert float(r1) == pytest.approx(3.0, abs=1e-5)
    assert float(r2) == pytest.approx(6.0, abs=1e-5)
