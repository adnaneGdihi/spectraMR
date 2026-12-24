"""Whitened guard DC: the clamp leaves noise-consistent bins alone and bounds the rest."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.m4raw_noise import (
    committed_raw_sigma,
    single_repetition_covariance,
)
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler
from spectramr.infrastructure.physics.residual_disc import project_residual
from spectramr.infrastructure.physics.whitened_guard_dc import (
    WhitenedGuardDataConsistency,
    committed_unit_cholesky,
)

C, H, W = 4, 16, 16


def _mix(matrix: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,bjhw->bihw", matrix.to(k.dtype), k)


def _unit_phase(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.exp(1j * 2 * math.pi * torch.rand(shape, generator=g)).to(torch.complex64)


def _whitened(
    layer: WhitenedGuardDataConsistency, k: torch.Tensor, y: torch.Tensor, sigma: torch.Tensor
):
    return _mix(torch.linalg.inv(layer.unwhiten), k - y) / sigma.view(-1, 1, 1, 1)


def test_the_unit_factor_reproduces_the_committed_covariance() -> None:
    unit = committed_unit_cholesky()
    rebuilt = unit @ unit.conj().T * committed_raw_sigma() ** 2
    assert torch.allclose(rebuilt, single_repetition_covariance(dtype=torch.complex128))
    assert torch.diagonal(unit @ unit.conj().T).real.mean().item() == pytest.approx(1.0)


def test_an_oracle_inside_the_noise_is_returned_bit_exact() -> None:
    torch.manual_seed(0)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    sigma = torch.tensor([0.2, 0.05])
    y = torch.randn(2, C, H, W, dtype=torch.complex64)
    k_pred = y + 0.5 * sigma.view(-1, 1, 1, 1) * _mix(layer.unwhiten, _unit_phase((2, C, H, W), 1))
    mask = torch.ones(2, 1, H, W)
    out = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)
    assert torch.equal(out, k_pred)
    assert float(layer._last_bind_fraction) < 1e-3


def test_planted_a_five_sigma_offset_ends_at_exactly_three_sigma() -> None:
    torch.manual_seed(1)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    sigma = torch.tensor([0.1, 0.3])
    y = torch.randn(2, C, H, W, dtype=torch.complex64)
    k_pred = y + 5.0 * sigma.view(-1, 1, 1, 1) * _mix(layer.unwhiten, _unit_phase((2, C, H, W), 2))
    mask = torch.zeros(2, 1, H, W)
    mask[..., ::2, :] = 1.0
    out = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)
    held = mask.bool().expand(2, C, H, W)
    w = _whitened(layer, out, y, sigma)
    assert torch.allclose(w.abs()[held], torch.full_like(w.abs()[held], 3.0), rtol=1e-4)
    assert torch.equal(out[~held], k_pred[~held])
    assert float(layer._last_bind_fraction) == 1.0


def test_pure_noise_binds_at_the_gaussian_tail_rate() -> None:
    """Noise drawn in raw units from the committed covariance: catches a sigma-convention slip."""
    g = torch.Generator().manual_seed(2026)
    shape = (16, C, 256, 256)  # 4.2M channel draws: SE ~ 5e-6 on 1.2e-4
    noise = M4RawNoiseSampler().sample(shape, torch.ones(256, 256, dtype=torch.bool), generator=g)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    sigma = torch.full((shape[0],), committed_raw_sigma())
    layer(
        torch.zeros_like(noise),
        noise,
        torch.ones(1, 1, 256, 256),
        is_kspace_domain=True,
        noise_sigma=sigma,
    )
    p, n = math.exp(-9.0), math.prod(shape)
    se = math.sqrt(p * (1 - p) / n)
    assert abs(float(layer._last_bind_fraction) - p) < 4 * se


def test_a_coil_permutation_with_a_matching_factor_permutes_the_result() -> None:
    torch.manual_seed(3)
    unit = committed_unit_cholesky().to(torch.complex64)
    perm = torch.tensor([2, 0, 3, 1])
    y = torch.randn(1, C, H, W, dtype=torch.complex64)
    k_pred = y + 4.0 * torch.randn(1, C, H, W, dtype=torch.complex64)
    radius = torch.full((1, 1, 1, 1), 3.0)
    base, bind = project_residual(k_pred, y, radius, unwhiten=unit)
    permuted, bind_p = project_residual(k_pred[:, perm], y[:, perm], radius, unwhiten=unit[perm])
    assert bool(bind.any())
    assert torch.allclose(permuted, base[:, perm], atol=1e-5)
    assert torch.equal(bind_p, bind)  # w is unchanged under P L, so the same channels bind


def test_interleaved_and_image_domain_inputs_round_trip() -> None:
    torch.manual_seed(4)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    sigma = torch.tensor([0.1])
    y = torch.randn(1, C, H, W, dtype=torch.complex64)
    k_pred = y + 10.0 * torch.randn(1, C, H, W, dtype=torch.complex64)
    mask = torch.ones(1, 1, H, W)
    ref = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)

    def interleave(z: torch.Tensor) -> torch.Tensor:
        return torch.stack([z.real, z.imag], dim=2).flatten(1, 2)

    real = layer(interleave(k_pred), interleave(y), mask, is_kspace_domain=True, noise_sigma=sigma)
    assert torch.equal(real, interleave(ref))
    image = layer(ifft2c(k_pred), y, mask, is_kspace_domain=False, noise_sigma=sigma)
    assert torch.allclose(fft2c(image), ref, atol=1e-4)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="enable_log_scaling: false"):
        WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=True)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="guard_radius"):
            WhitenedGuardDataConsistency(guard_radius=bad, log_scaled=False)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    y = torch.zeros(1, C, H, W, dtype=torch.complex64)
    with pytest.raises(ValueError, match="noise_sigma_source: committed"):
        layer(y, y, torch.ones(1, 1, H, W), is_kspace_domain=True)
    two = torch.zeros(1, 2, H, W, dtype=torch.complex64)
    with pytest.raises(ValueError, match="carries 2 coils"):
        layer(two, two, torch.ones(1, 1, H, W), is_kspace_domain=True, noise_sigma=torch.ones(1))


def test_the_disc_projection_is_the_identity_factor_case() -> None:
    """``unwhiten = I`` and the isotropic disc agree: one owner, two layers."""
    torch.manual_seed(5)
    y = torch.randn(2, C, H, W, dtype=torch.complex64)
    k_pred = y + 3.0 * torch.randn(2, C, H, W, dtype=torch.complex64)
    radius = torch.full((2, 1, 1, 1), 2.0)
    iso, bind_iso = project_residual(k_pred, y, radius)
    eye, bind_eye = project_residual(
        k_pred, y, radius, unwhiten=torch.eye(C, dtype=torch.complex64)
    )
    assert torch.allclose(iso, eye, atol=1e-6)
    assert torch.equal(bind_iso, bind_eye)


def test_half_precision_input_is_clamped_in_complex64() -> None:
    """PLANTED: fp16 Re/Im made ComplexHalf, which the whitening inverse refused."""
    torch.manual_seed(6)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    sigma = torch.tensor([0.1])
    y = torch.randn(1, C, H, W, dtype=torch.complex64)
    k_pred = y + 10.0 * torch.randn(1, C, H, W, dtype=torch.complex64)
    mask = torch.ones(1, 1, H, W)

    def interleave(z: torch.Tensor) -> torch.Tensor:
        return torch.stack([z.real, z.imag], dim=2).flatten(1, 2)

    half = layer(
        interleave(k_pred).half(),
        interleave(y).half(),
        mask,
        is_kspace_domain=True,
        noise_sigma=sigma,
    )
    full = layer(
        interleave(k_pred).half().float(),
        interleave(y).half().float(),
        mask,
        is_kspace_domain=True,
        noise_sigma=sigma,
    )
    assert half.dtype == torch.float16
    assert torch.allclose(half.float(), full, atol=1e-2, rtol=1e-3)


def test_the_committed_basis_is_bit_identical_to_the_committed_factor_clamp() -> None:
    """``noise_basis='committed'`` (the default) is the pre-``noise_basis`` guard, bit for bit."""
    torch.manual_seed(7)
    sigma = torch.tensor([0.1, 0.3])
    y = torch.randn(2, C, H, W, dtype=torch.complex64)
    k_pred = y + 4.0 * torch.randn(2, C, H, W, dtype=torch.complex64)
    mask = torch.zeros(2, 1, H, W)
    mask[..., ::3, :] = 1.0
    unit = committed_unit_cholesky()
    ref, _ = project_residual(
        k_pred,
        y,
        3.0 * sigma.view(-1, 1, 1, 1),
        unwhiten=unit.to(torch.complex64),
        whiten=torch.linalg.inv(unit).to(torch.complex64),
        eps=1e-8,
    )
    ref = torch.where(mask.bool().expand(2, C, H, W), ref, k_pred)
    for layer in (
        WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False),
        WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="committed"),
    ):
        out = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)
        assert torch.equal(out, ref)


@pytest.mark.parametrize("coils", [3, 4, 8])
def test_the_identity_basis_is_the_isotropic_disc_for_any_coil_count(coils: int) -> None:
    torch.manual_seed(8)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="identity")
    assert layer.unwhiten is None and layer.whiten is None
    sigma = torch.tensor([0.2, 0.05])
    y = torch.randn(2, coils, H, W, dtype=torch.complex64)
    k_pred = y + 2.0 * torch.randn(2, coils, H, W, dtype=torch.complex64)
    mask = torch.zeros(2, 1, H, W)
    mask[..., ::2, :] = 1.0
    out = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)
    disc, _ = project_residual(k_pred, y, 3.0 * sigma.view(-1, 1, 1, 1))
    assert torch.equal(out, torch.where(mask.bool().expand_as(k_pred), disc, k_pred))


def test_the_identity_basis_returns_unclamped_measured_bins_exactly() -> None:
    """PLANTED: ``y + (k_pred - y)`` rounds away from ``k_pred`` on most unclamped bins."""
    g = torch.Generator().manual_seed(11)
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="identity")
    sigma = torch.tensor([1.0])
    y = 0.3 * torch.randn(1, 6, H, W, dtype=torch.complex64, generator=g)
    k_pred = torch.randn(1, 6, H, W, dtype=torch.complex64, generator=g)
    assert not torch.equal(y + (k_pred - y), k_pred)  # the rounding this test exists for
    out = layer(k_pred, y, torch.ones(1, 1, H, W), is_kspace_domain=True, noise_sigma=sigma)
    unclamped = (k_pred - y).abs() <= 3.0 * sigma
    assert bool(unclamped.float().mean() > 0.9)
    assert torch.equal(out[unclamped], k_pred[unclamped])


def test_planted_identity_basis_pulls_a_five_sigma_offset_to_three_sigma() -> None:
    """PLANTED: a 5 sigma offset on every coil of whitened k-space ends at exactly 3 sigma."""
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="identity")
    sigma = torch.tensor([0.1, 0.3])
    y = torch.randn(2, 6, H, W, dtype=torch.complex64, generator=torch.Generator().manual_seed(9))
    k_pred = y + 5.0 * sigma.view(-1, 1, 1, 1) * _unit_phase((2, 6, H, W), 10)
    mask = torch.zeros(2, 1, H, W)
    mask[..., ::2, :] = 1.0
    out = layer(k_pred, y, mask, is_kspace_domain=True, noise_sigma=sigma)
    held = mask.bool().expand(2, 6, H, W)
    r = ((out - y) / sigma.view(-1, 1, 1, 1)).abs()
    assert torch.allclose(r[held], torch.full_like(r[held], 3.0), rtol=1e-4)
    assert torch.equal(out[~held], k_pred[~held])
    assert float(layer._last_bind_fraction) == 1.0


def test_an_unknown_noise_basis_is_refused() -> None:
    with pytest.raises(ValueError, match="noise_basis='cholesky'"):
        WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="cholesky")


def test_committed_factor_builds_under_a_meta_default_device() -> None:
    """Meta-device parameter counts build the guard; its constant factor stays on the CPU."""
    from spectramr.infrastructure.physics import whitened_guard_dc
    from spectramr.infrastructure.physics.m4raw_noise import committed_raw_sigma

    expected = whitened_guard_dc.committed_unit_cholesky()
    whitened_guard_dc._unit_cholesky.cache_clear()
    committed_raw_sigma.cache_clear()
    with torch.device("meta"):
        factor = whitened_guard_dc.committed_unit_cholesky()
    assert factor.device.type == "cpu"
    assert torch.equal(factor, expected)
