"""Coil basis: ZCA whitening, the measurement-noise owner and the coil-map phase anchor."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.coil_basis import (
    NOISE_SIGMA_SOURCES,
    anchor_map_phase,
    measurement_noise_sigma,
    raw_unit_noise_sigma,
    supplies_noise_sigma,
    whiten_coils,
    whitened_noise_sigma,
    zca_whitener,
)
from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_power_iter
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.m4raw_noise import (
    committed_noise_sigma,
    committed_raw_sigma,
    single_repetition_covariance,
)
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler

PERM = torch.tensor([2, 0, 3, 1])


def _mix(matrix: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,...jhw->...ihw", matrix.to(k.dtype), k)


def _random_unitary(c: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(c, c, dtype=torch.complex128, generator=g))
    return q.to(torch.complex64)


def test_the_identity_covariance_gives_the_identity_whitener() -> None:
    whiten, unwhiten = zca_whitener(torch.eye(5))
    eye = torch.eye(5, dtype=torch.complex64)
    assert torch.allclose(whiten, eye) and torch.allclose(unwhiten, eye)
    k = torch.randn(2, 5, 4, 4, dtype=torch.complex64)
    assert torch.allclose(whiten_coils(k, whiten), k)


def test_whitened_committed_noise_has_unit_covariance() -> None:
    g = torch.Generator().manual_seed(11)
    noise = M4RawNoiseSampler().sample(
        (8, 4, 64, 64), torch.ones(64, 64, dtype=torch.bool), generator=g
    )
    whiten, unwhiten = zca_whitener(single_repetition_covariance())
    w = whiten_coils(noise, whiten).permute(1, 0, 2, 3).reshape(4, -1)
    cov = (w @ w.conj().T) / w.shape[1]
    assert torch.allclose(cov, torch.eye(4, dtype=cov.dtype), atol=0.02)
    assert torch.allclose(whiten @ unwhiten, torch.eye(4, dtype=torch.complex64), atol=1e-5)


def test_a_float32_fitted_covariance_is_accepted() -> None:
    """PLANTED: a 1e-12 Hermitian tolerance refused a fitted matrix off by float32 rounding."""
    g = torch.Generator().manual_seed(12)
    x = torch.randn(4, 4096, dtype=torch.complex64, generator=g)
    fitted = torch.einsum("cn,dn->cd", x, x.conj()) / x.shape[1]
    rounding = 1e-7 * float(fitted.abs().max()) * torch.randn(4, 4, generator=g)
    whiten, unwhiten = zca_whitener(fitted + rounding)
    assert torch.allclose(whiten @ unwhiten, torch.eye(4, dtype=torch.complex64), atol=1e-4)


def test_planted_cholesky_whitening_is_not_permutation_equivariant_and_zca_is() -> None:
    """PLANTED: inv(chol(P S P^T)) P != P inv(chol(S)); ZCA satisfies the identity."""
    sigma = single_repetition_covariance(dtype=torch.complex128)
    p = torch.eye(4, dtype=sigma.dtype)[PERM]
    permuted = p @ sigma @ p.T

    chol = torch.linalg.inv(torch.linalg.cholesky(sigma))
    chol_p = torch.linalg.inv(torch.linalg.cholesky(permuted))
    assert not torch.allclose(chol_p @ p, p @ chol, atol=1e-3)

    zca, _ = zca_whitener(sigma)
    zca_p, _ = zca_whitener(permuted)
    assert torch.allclose(zca_p @ p.to(zca.dtype), p.to(zca.dtype) @ zca, atol=1e-5)


def test_interleaved_and_complex_layouts_whiten_alike() -> None:
    whiten, _ = zca_whitener(single_repetition_covariance())
    k = torch.randn(2, 4, 6, 6, dtype=torch.complex64)
    real = torch.stack([k.real, k.imag], dim=2).flatten(1, 2)
    out = whiten_coils(real, whiten)
    expected = whiten_coils(k, whiten)
    assert out.dtype == real.dtype
    assert torch.allclose(out, torch.stack([expected.real, expected.imag], dim=2).flatten(1, 2))


def test_refusals() -> None:
    with pytest.raises(ValueError, match="condition number"):
        zca_whitener(torch.diag(torch.tensor([1.0, 1e-8])))
    with pytest.raises(ValueError, match="positive definite"):
        zca_whitener(torch.diag(torch.tensor([1.0, -1.0])))
    with pytest.raises(ValueError, match="not Hermitian"):
        zca_whitener(torch.tensor([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="carries 3 coils"):
        whiten_coils(torch.zeros(1, 3, 4, 4, dtype=torch.complex64), torch.eye(4))


class TestMeasurementNoiseSigma:
    def test_committed_is_the_committed_matrix_level(self) -> None:
        scale = torch.tensor([2.0, 5.0])
        assert torch.equal(
            measurement_noise_sigma("committed", scale, 4, "m4raw"),
            committed_noise_sigma(scale, 4, "m4raw"),
        )

    def test_whitened_is_unit_noise_over_the_scale_for_any_coil_count(self) -> None:
        scale = torch.tensor([2.0, 4.0])
        expected = torch.tensor([0.5, 0.25])
        assert torch.equal(whitened_noise_sigma(scale), expected)
        assert torch.equal(
            measurement_noise_sigma("whitened", scale, 13, "fastmri_brain"), expected
        )

    def test_estimate_supplies_nothing_and_an_unknown_source_raises(self) -> None:
        assert measurement_noise_sigma("estimate", torch.ones(2), 4, "m4raw") is None
        with pytest.raises(ValueError, match="'per_scan' is not one of"):
            measurement_noise_sigma("per_scan", torch.ones(2), 4, "m4raw")
        with pytest.raises(ValueError, match="supplies no noise level"):
            raw_unit_noise_sigma("estimate")

    def test_every_supplying_source_has_a_unit_scale_level(self) -> None:
        supplying = {s for s in NOISE_SIGMA_SOURCES if supplies_noise_sigma(s)}
        assert supplying == {"committed", "whitened"}
        assert raw_unit_noise_sigma("committed") == committed_raw_sigma()
        assert raw_unit_noise_sigma("whitened") == 1.0


class TestAnchorMapPhase:
    """An estimator leaves the phase of each pixel free; the anchor fixes it from the data."""

    C, H, W = 4, 32, 32

    def _kspace(self) -> torch.Tensor:
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, self.H), torch.linspace(-1, 1, self.W), indexing="ij"
        )
        image = (1.0 + 0.5 * torch.cos(2 * xx) * torch.sin(yy)) * torch.exp(
            1j * (0.8 * xx + 0.5 * yy)
        )
        centres = [(-0.9, -0.9), (0.9, -0.9), (-0.9, 0.9), (0.9, 0.9)]
        maps = torch.stack(
            [
                torch.exp(-((xx - a) ** 2 + (yy - b) ** 2))
                * torch.exp(1j * (a * yy + b * xx + 0.3 * c))
                for c, (a, b) in enumerate(centres)
            ]
        )
        return fft2c((maps * image)[None].to(torch.complex64))

    def _combined(
        self, k: torch.Tensor, *, anchored: bool, turn: torch.Tensor | float = 1.0
    ) -> torch.Tensor:
        box = torch.zeros(1, 1, self.H, self.W)
        box[..., self.W // 2 - 6 : self.W // 2 + 6] = 1.0
        acs = k * box
        maps = estimate_csm_power_iter(acs, self.C) * turn
        if anchored:
            maps = anchor_map_phase(maps, acs)
        return (maps.conj() * ifft2c(k)).sum(dim=1)

    @staticmethod
    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm())

    def test_the_anchored_combination_is_invariant_to_permutation_and_unitary_mixing(self) -> None:
        k = self._kspace()
        base = self._combined(k, anchored=True)
        assert self._rel(self._combined(k[:, PERM], anchored=True), base) < 1e-5
        mixed = _mix(_random_unitary(self.C, 0), k)
        assert self._rel(self._combined(mixed, anchored=True), base) < 1e-5

    def test_the_anchor_removes_a_phase_that_differs_from_pixel_to_pixel(self) -> None:
        """PLANTED: turning each pixel of the maps moves the unanchored image by O(1)."""
        k = self._kspace()
        gen = torch.Generator().manual_seed(0)
        turn = torch.exp(2j * torch.pi * torch.rand(1, 1, self.H, self.W, generator=gen))
        base = self._combined(k, anchored=False)
        assert self._rel(self._combined(k, anchored=False, turn=turn), base) > 0.5
        base = self._combined(k, anchored=True)
        assert self._rel(self._combined(k, anchored=True, turn=turn), base) < 1e-5

    def test_a_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="must match"):
            anchor_map_phase(
                torch.zeros(1, 4, 8, 8, dtype=torch.complex64), torch.zeros(1, 3, 8, 8)
            )


def test_a_per_row_whitener_mixes_each_row_with_its_own_matrix() -> None:
    gen = torch.Generator().manual_seed(5)
    k = torch.randn(3, 8, 6, 10, generator=gen)
    mats = torch.randn(3, 4, 4, dtype=torch.complex64, generator=gen)
    batched = whiten_coils(k, mats)
    rows = torch.cat([whiten_coils(k[b : b + 1], mats[b]) for b in range(3)])
    torch.testing.assert_close(batched, rows)
    with pytest.raises(ValueError, match="rows needs"):
        whiten_coils(k[:2], mats)


def test_declared_coil_count_reads_the_model_and_checks_the_tensor() -> None:
    from spectramr.infrastructure.physics.coil_basis import declared_coil_count

    assert declared_coil_count(torch.zeros(1, 8, 4, 4), 8) == 4
    assert declared_coil_count(torch.zeros(1, 4, 4, 4, dtype=torch.complex64), 8) == 4
    assert declared_coil_count(torch.zeros(1, 1, 4, 4), 1) == 1  # one real channel, lifted
    with pytest.raises(ValueError, match="carries 3 coils, but the model declares 4"):
        declared_coil_count(torch.zeros(1, 6, 4, 4), 8)


def test_zca_runs_spectramr_io_eigh_and_equals_the_torch_result(monkeypatch) -> None:
    from tests.unit.infrastructure.physics._sio_spy import spy_ops

    a = torch.randn(6, 6, dtype=torch.complex128, generator=torch.Generator().manual_seed(5))
    cov = a @ a.conj().T + torch.eye(6, dtype=torch.complex128)
    seen = spy_ops(monkeypatch)
    whiten, unwhiten = zca_whitener(cov)
    assert seen == [("linalg:eigh", "cpu")]
    w, v = torch.linalg.eigh(cov)
    root = w.sqrt().to(v.dtype)
    torch.testing.assert_close(whiten, ((v / root) @ v.conj().T).to(torch.complex64))
    torch.testing.assert_close(unwhiten, ((v * root) @ v.conj().T).to(torch.complex64))


def test_probe_coil_maps_are_distinct_and_unit_rss() -> None:
    from spectramr.infrastructure.physics.coil_basis import probe_coil_maps

    maps = probe_coil_maps(4, 12, 10, torch.device("cpu"))
    assert maps.shape == (4, 12, 10)
    torch.testing.assert_close(maps.abs().square().sum(0), torch.ones(12, 10))
    assert not torch.allclose(maps[0], maps[1])
