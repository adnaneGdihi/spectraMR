"""The PC sampler's consistency steps: grid_real projects, sense_complex descends ||Ax - y||."""

from __future__ import annotations

import itertools

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.diffusion.samplers.pc_consistency import (
    PC_CONSISTENCY,
    GridRealConsistency,
    SenseComplexConsistency,
    pc_consistency,
)

pytestmark = pytest.mark.unit

_C, _N = 4, 16


def _maps(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(1, _C, _N, _N, dtype=torch.complex64, generator=g)
    return maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()


def _mask() -> torch.Tensor:
    mask = torch.zeros(1, 1, _N, _N)
    mask[..., ::3] = 1
    mask[..., 6:10] = 1
    return mask


def _residual(x: torch.Tensor, y: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor) -> float:
    return float((MulticoilEIOperator(maps, mask, where="test").forward(x) - y).norm())


def test_grid_real_is_an_exact_projection() -> None:
    """On a support closed under k -> -k and a real image, the real-part blend is a projection."""
    torch.manual_seed(0)
    mask = torch.zeros(1, 1, _N, _N)
    mask[..., 6:11] = 1  # columns 8 +- 2 around the centre column 8
    mask[..., 4] = mask[..., 12] = 1
    y = fft2c(torch.rand(1, 1, _N, _N)) * mask
    step = GridRealConsistency(y, mask, 1.0)
    once = step(torch.randn(1, 1, _N, _N))
    assert torch.allclose(step(once), once, atol=1e-5)
    assert torch.allclose(fft2c(once) * mask, y, atol=1e-5)


def test_sense_complex_keeps_a_consistent_image_fixed() -> None:
    maps, mask = _maps(), _mask()
    x_star = torch.randn(1, 2, _N, _N)
    y = MulticoilEIOperator(maps, mask, where="test").forward(x_star)
    out = SenseComplexConsistency(y, mask, 1.0, maps)(x_star)
    assert torch.allclose(out, x_star, atol=1e-5)


@pytest.mark.parametrize("weight", [0.25, 0.5, 1.0])
def test_sense_complex_residual_is_non_increasing(weight: float) -> None:
    maps, mask = _maps(1), _mask()
    torch.manual_seed(1)
    y = MulticoilEIOperator(maps, mask, where="test").forward(torch.randn(1, 2, _N, _N))
    step = SenseComplexConsistency(y, mask, weight, maps)
    x = torch.randn(1, 2, _N, _N)
    residuals = [_residual(x, y, maps, mask)]
    for _ in range(10):
        x = step(x)
        residuals.append(_residual(x, y, maps, mask))
    assert all(b <= a + 1e-5 for a, b in itertools.pairwise(residuals))
    assert residuals[-1] < residuals[0]


def test_sense_complex_updates_the_imaginary_channel() -> None:
    """The step is complex-linear: rotating the problem by i rotates the update by i."""
    maps, mask = _maps(2), _mask()
    torch.manual_seed(2)
    real = torch.randn(1, 2, _N, _N)
    real[:, 1] = 0.0
    rotated = torch.stack([-real[:, 1], real[:, 0]], dim=1)  # i * real
    op = MulticoilEIOperator(maps, mask, where="test")
    zero = torch.zeros(1, 2, _N, _N)
    out_real = SenseComplexConsistency(op.forward(real), mask, 1.0, maps)(zero)
    out_rot = SenseComplexConsistency(op.forward(rotated), mask, 1.0, maps)(zero)
    assert out_rot[:, 1].abs().sum() > 0
    assert torch.allclose(out_rot[:, 1], out_real[:, 0], atol=1e-6)
    assert torch.allclose(out_rot[:, 0], -out_real[:, 1], atol=1e-6)


def test_sense_complex_is_not_a_projection() -> None:
    """``A A^H != M`` since ``S S^H != I``: a second step still moves the image."""
    maps, mask = _maps(3), _mask()
    torch.manual_seed(3)
    y = MulticoilEIOperator(maps, mask, where="test").forward(torch.randn(1, 2, _N, _N))
    step = SenseComplexConsistency(y, mask, 1.0, maps)
    once = step(torch.randn(1, 2, _N, _N))
    assert not torch.allclose(step(once), once, atol=1e-4)


def test_names_and_maps_are_checked() -> None:
    assert set(PC_CONSISTENCY) == {"grid_real", "sense_complex"}
    assert pc_consistency("sense_complex") is SenseComplexConsistency
    with pytest.raises(ValueError, match="registered"):
        pc_consistency("hard")
    maps, mask = _maps(), _mask()
    y = torch.zeros(1, _C, _N, _N, dtype=torch.complex64)
    with pytest.raises(ValueError, match="needs the coil maps"):
        SenseComplexConsistency(y, mask, 1.0, None)
    with pytest.raises(TypeError, match="complex coil maps"):
        SenseComplexConsistency(y, mask, 1.0, maps.abs())
    with pytest.raises(ValueError, match="reads no coil maps"):
        GridRealConsistency(y[:, :1], mask, 1.0, maps)


# ---------------------------------------------------------------------------
# The operator the SENSE step inverts, and the compression the backbone undoes.
# ---------------------------------------------------------------------------

_H, _W = 12, 20  # non-square on purpose


def _line_mask(axis: int) -> torch.Tensor:
    mask = torch.zeros(2, 1, _H, _W)
    index = [slice(None)] * 4
    index[axis] = slice(None, None, 3)
    mask[tuple(index)] = 1
    return mask


def _complex_maps(scale: tuple[float, float] = (1.0, 1.0)) -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    maps = torch.randn(2, _C, _H, _W, dtype=torch.complex64, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    return maps * torch.tensor(scale).view(2, 1, 1, 1)


def _inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b.conj()).sum()


@pytest.mark.parametrize("axis", [-1, -2])
def test_the_sense_operator_and_its_adjoint_are_a_pair(axis: int) -> None:
    g = torch.Generator().manual_seed(8)
    op = MulticoilEIOperator(_complex_maps(), _line_mask(axis), where="test")
    x = torch.randn(2, 1, _H, _W, dtype=torch.complex64, generator=g)
    y = torch.randn(2, _C, _H, _W, dtype=torch.complex64, generator=g)
    lhs = _inner(op.forward(torch.cat([x.real, x.imag], dim=1)), y)
    rhs = _inner(x, op.adjoint(y))
    assert float((lhs - rhs).abs() / lhs.abs()) < 1e-5


@pytest.mark.parametrize("scale", [(1.0, 1.0), (0.5, 3.0)])
def test_the_per_sample_step_never_exceeds_one_over_the_operator_norm(scale: tuple) -> None:
    """Power iteration on A^H A stays at or below each sample's L = max_r sum_c |S_c(r)|^2."""
    maps, mask = _complex_maps(scale), _line_mask(-1)
    op = MulticoilEIOperator(maps, mask, where="test")
    y = torch.zeros(2, _C, _H, _W, dtype=torch.complex64)
    lipschitz = (1.0 / SenseComplexConsistency(y, mask, 1.0, maps).step).flatten()
    v = torch.randn(2, 2, _H, _W, generator=torch.Generator().manual_seed(9))
    for _ in range(100):
        w = op.adjoint(op.forward(v))
        w = torch.cat([w.real, w.imag], dim=1)
        norm = w.flatten(1).norm(dim=1) / v.flatten(1).norm(dim=1)
        v = w / w.flatten(1).norm(dim=1).view(2, 1, 1, 1)
    assert bool((norm <= lipschitz * (1 + 1e-5)).all()), (norm, lipschitz)
    expected = torch.tensor(scale) ** 2
    assert torch.allclose(lipschitz, expected, rtol=1e-5)


@pytest.mark.parametrize("magnitude", [1e-4, 1e-2, 1.0, 1e3])
def test_the_log1p_round_trip_the_backbone_uses(magnitude: float) -> None:
    """Measured relative error <= 3e-7 (float32); asserted below 1e-6."""
    from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log

    phase = torch.rand(1, _C, 8, 8, generator=torch.Generator().manual_seed(0)) * 6.2832
    k = torch.polar(torch.full_like(phase, magnitude), phase)
    x = torch.view_as_real(k).movedim(-1, 2).flatten(1, 2)
    back = decompress_kspace_log(compress_kspace_log(x, channel_dim=1), channel_dim=1)
    assert float((back - x).norm() / x.norm()) < 1e-6
