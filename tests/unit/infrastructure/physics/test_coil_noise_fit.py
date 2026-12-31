"""The scalar sigma of one scan from its coil null space (the (C, C) fit is spectramr_io's)."""

from __future__ import annotations

import pytest
import torch


class TestTheScalarSigma:
    r"""``sigma_from_coil_nullspace``: one number, without the ``(C, C)`` tensor.

    Robust SSDU's ``noise_std`` is a scalar, and forming a per-pixel projector
    to get it would be ~0.8 s of eigendecomposition per slice inside a training
    step. For an idempotent projector ``E||P y||^2 = trace(Sigma P) ~ sigma^2
    (C-k)``, and ``||P y||^2 = ||y||^2 - |<s_hat, y>|^2``, so the projector is
    never formed and the cost is O(BCHW).
    """

    @staticmethod
    def _scene(gain: float, coils: int = 4, size: int = 128):
        """``(coil images, true maps, true magnitude sigma)`` at ``gain`` x M4Raw."""
        from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

        torch.manual_seed(0)
        cov = single_repetition_covariance().to(torch.complex64)
        chol = torch.linalg.cholesky(cov.to(torch.complex128)).to(torch.complex64)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij"
        )
        anatomy = (((xx**2 + yy**2) < 0.5).float() * (0.6 + 0.4 * torch.rand(size, size))).to(
            torch.complex64
        )
        centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)][:coils]
        maps = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres]).to(
            torch.complex64
        )
        maps = maps * torch.exp(
            1j * torch.stack([k * xx for k in range(coils)]).to(torch.complex64)
        )
        maps = maps / maps.abs().pow(2).sum(0, keepdim=True).sqrt().clamp(min=1e-6)
        white = (torch.randn(coils, size, size) + 1j * torch.randn(coils, size, size)).to(
            torch.complex64
        ) / (2**0.5)
        images = maps * anatomy * 30.0 + torch.einsum("ij,jhw->ihw", chol * gain, white)
        sigma = float(cov.diagonal().real.mean() ** 0.5) * gain
        return images.unsqueeze(0), maps.unsqueeze(0), sigma

    @pytest.mark.parametrize("gain", [0.5, 1.0, 2.0, 4.0])
    def test_it_recovers_a_known_sigma(self, gain: float) -> None:
        """Within 2% across an 8x span of noise, with exact maps."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, truth = self._scene(gain)
        assert float(sigma_from_coil_nullspace(images, maps)) == pytest.approx(truth, rel=0.02)

    def test_each_slice_of_a_batch_gets_its_own_sigma(self) -> None:
        """A batch mixes slices whose normalised noise differs ~10x (audit 2026-10-09);
        the pooled sqrt(mean sigma^2) over-injected the quiet slice ~7x."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        quiet, maps, low = self._scene(0.5)
        loud, _, high = self._scene(4.0)
        sigma = sigma_from_coil_nullspace(torch.cat([quiet, loud]), torch.cat([maps, maps]))
        assert sigma.shape == (2,)
        assert float(sigma[0]) == pytest.approx(low, rel=0.02)
        assert float(sigma[1]) == pytest.approx(high, rel=0.02)
        # Planted: the pooled value both slices used to share.
        pooled = (sigma.pow(2).mean()).sqrt()
        assert float(pooled) > 2 * low

    def test_pixels_without_map_support_do_not_enter_the_fit(self) -> None:
        """Where ESPIRiT zeroes the maps the residual is all C noise dimensions, and
        dividing it by C - 1 read the noise high."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, truth = self._scene(1.0)
        cut = maps.clone()
        cut[..., : maps.shape[-1] // 2] = 0  # half the field of view without support
        assert float(sigma_from_coil_nullspace(images, cut)) == pytest.approx(truth, rel=0.03)

    def test_it_is_insensitive_to_the_anatomy_brightness(self) -> None:
        """The whole premise: the null space carries noise and none of the signal."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, truth = self._scene(1.0)
        brighter = images + maps.squeeze(0).unsqueeze(0) * 500.0
        assert float(sigma_from_coil_nullspace(brighter, maps)) == pytest.approx(truth, rel=0.05)

    def test_magnitude_maps_raise(self) -> None:
        """A real projector leaves the phase half of the null space in the residual."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, _ = self._scene(1.0)
        with pytest.raises(ValueError, match="COMPLEX"):
            sigma_from_coil_nullspace(images, maps.abs())

    def test_a_single_coil_raises(self) -> None:
        """With one coil the null space is empty; there is nothing to measure."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, _ = self._scene(1.0)
        with pytest.raises(ValueError, match="at least 2 coils"):
            sigma_from_coil_nullspace(images[:, :1], maps[:, :1])

    def test_a_shape_mismatch_raises(self) -> None:
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_coil_nullspace

        images, maps, _ = self._scene(1.0)
        with pytest.raises(ValueError, match="per-pixel"):
            sigma_from_coil_nullspace(images[..., :64], maps)


class TestTheBatchWrapper:
    """``sigma_from_kspace_batch``: the shape the training step actually holds."""

    @staticmethod
    def _kspace_and_maps():
        from spectramr.infrastructure.physics.fft_ops import fft2c

        images, maps, truth = TestTheScalarSigma._scene(1.0)
        return fft2c(images), maps, truth

    def test_complex_and_interleaved_kspace_agree(self) -> None:
        """The loader serves real/imag interleaved; the strategy may hold either."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        kspace, maps, _ = self._kspace_and_maps()
        interleaved = torch.zeros(1, 2 * kspace.shape[1], *kspace.shape[-2:])
        interleaved[:, 0::2] = kspace.real
        interleaved[:, 1::2] = kspace.imag
        assert float(sigma_from_kspace_batch(kspace, maps)) == pytest.approx(
            float(sigma_from_kspace_batch(interleaved, maps)), rel=1e-5
        )

    def test_it_measures_in_the_image_domain(self) -> None:
        """The rank-one coil model does not hold in k-space, so a k-space read
        would measure the anatomy rather than the noise."""
        from spectramr.infrastructure.physics.coil_noise_fit import (
            sigma_from_coil_nullspace,
            sigma_from_kspace_batch,
        )

        kspace, maps, _ = self._kspace_and_maps()
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        assert float(sigma_from_kspace_batch(kspace, maps)) == pytest.approx(
            float(sigma_from_coil_nullspace(ifft2c(kspace), maps)), rel=1e-6
        )

    def test_absent_maps_raise_rather_than_returning_a_constant(self) -> None:
        """A consumer asks for this BECAUSE it does not trust the constant."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        kspace, _, _ = self._kspace_and_maps()
        with pytest.raises(ValueError, match="needs complex coil sensitivities"):
            sigma_from_kspace_batch(kspace, None)

    def test_combined_coils_raise(self) -> None:
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        _, maps, _ = self._kspace_and_maps()
        with pytest.raises(ValueError, match="already combined"):
            sigma_from_kspace_batch(torch.randn(1, 3, 128, 128), maps)



class TestTheBatchSupportPolicy:
    """``sigma_from_kspace_batch(..., support_policy=...)``, the batch-time entry."""

    @staticmethod
    def _undersampled(keep: torch.Tensor):
        from spectramr.infrastructure.physics.fft_ops import fft2c

        images, maps, truth = TestTheScalarSigma._scene(1.0)
        return fft2c(images) * keep, maps, truth

    @staticmethod
    def _band(width: int = 128, sampled: int = 97) -> torch.Tensor:
        keep = torch.zeros(width, dtype=torch.bool)
        keep[:sampled] = True
        return keep

    def test_the_legacy_call_is_low_by_sqrt_f_on_a_band(self) -> None:
        """The planted defect #2322 suspected for this function: zero columns, no correction."""
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        kspace, maps, truth = self._undersampled(self._band())
        legacy = float(sigma_from_kspace_batch(kspace, maps))
        assert legacy == pytest.approx(truth * (97 / 128) ** 0.5, rel=0.03)

    @pytest.mark.parametrize("policy", ["band", "acs"])
    def test_a_band_is_corrected_under_either_policy(self, policy) -> None:
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        kspace, maps, truth = self._undersampled(self._band())
        got = float(sigma_from_kspace_batch(kspace, maps, support_policy=policy))
        assert got == pytest.approx(truth, rel=0.03)

    def test_random_undersampling_is_fitted_on_its_acs_run(self) -> None:
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        keep = torch.rand(128, generator=torch.Generator().manual_seed(3)) < 0.25
        keep[52:76] = True
        keep[51] = False
        keep[76] = False
        kspace, maps, truth = self._undersampled(keep)
        got = float(sigma_from_kspace_batch(kspace, maps, support_policy="acs"))
        assert got == pytest.approx(truth, rel=0.05)
        with pytest.raises(ValueError, match="gaps"):
            sigma_from_kspace_batch(kspace, maps, support_policy="band")

    def test_a_narrow_acs_does_not_read_the_signal_leak_as_noise(self) -> None:
        """Planted: a bright, soft-edged object behind varying maps, fitted on 24 of 128 columns."""
        from spectramr.infrastructure.physics.coil_noise_fit import (
            sigma_from_coil_nullspace,
            sigma_from_kspace_batch,
        )
        from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

        noisy, maps, _ = TestTheScalarSigma._scene(0.5)
        yy, xx = torch.meshgrid(*(torch.linspace(-1, 1, 128),) * 2, indexing="ij")
        obj = torch.sigmoid((0.5 - xx**2 - yy**2) * 20).to(torch.complex64) * 3000.0
        noise = noisy - maps * (noisy * maps.conj()).sum(1, keepdim=True)
        kspace = fft2c(maps * obj + noise)
        keep = torch.zeros(128, dtype=torch.bool)
        keep[52:76] = True
        keep[::9] = True
        columns_only = torch.zeros(128, dtype=torch.bool)
        columns_only[52:76] = True
        unfiltered = sigma_from_coil_nullspace(
            ifft2c(kspace * columns_only), maps, fraction=torch.tensor([24 / 128])
        )
        truth_in_null_space = float(
            sigma_from_coil_nullspace(noise, maps)
        )
        assert float(unfiltered) > 1.2 * truth_in_null_space
        got = float(sigma_from_kspace_batch(kspace * keep, maps, support_policy="acs"))
        assert got == pytest.approx(truth_in_null_space, rel=0.08)

    def test_an_unknown_policy_raises(self) -> None:
        from spectramr.infrastructure.physics.coil_noise_fit import sigma_from_kspace_batch

        kspace, maps, _ = self._undersampled(self._band())
        with pytest.raises(ValueError, match="support_policy"):
            sigma_from_kspace_batch(kspace, maps, support_policy="whole")
