"""Unit tests for FFT operations."""

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import (
    _to_complex,
    _to_ri,
    coil_combine,
    fft2c,
    fft2c_masked,
    ifft2c,
    sense_adjoint,
    sense_forward,
)


class TestToComplex:
    """Test _to_complex conversion function."""

    def test_complex_tensor_unchanged(self):
        """Test that complex tensors are returned unchanged."""
        x = torch.randn(2, 3, 4, dtype=torch.complex64)

        result = _to_complex(x)

        assert torch.is_complex(result)
        assert result.dtype == torch.complex64

    def test_real_tensor_to_complex(self):
        """Test conversion of real tensor to complex."""
        x = torch.randn(2, 3, 4)

        result = _to_complex(x)

        assert torch.is_complex(result)

    def test_real_imag_stacked_conversion(self):
        """Test conversion of real-imag stacked tensor."""
        # Shape: (2, 3, 4, 2) where last dim is real, imag
        x = torch.randn(2, 3, 4, 2)

        result = _to_complex(x)

        assert torch.is_complex(result)

    def test_channel_2_conversion(self):
        """Test conversion of [B, 2, H, W] format (common in PyTorch)."""
        # Shape: (2, 2, 4, 4) where channel dim is real, imag
        x = torch.randn(2, 2, 4, 4)

        result = _to_complex(x)

        assert torch.is_complex(result)


class TestToRI:
    """Test _to_ri conversion function."""

    def test_complex_to_real_imag(self):
        """Test conversion of complex to real-imag stacked."""
        x = torch.randn(2, 3, 4, dtype=torch.complex64)

        result = _to_ri(x)

        assert not torch.is_complex(result)
        assert result.shape[-1] == 2

    def test_real_tensor_to_ri(self):
        """Test conversion of real tensor (adds zero imag)."""
        x = torch.randn(2, 3, 4)

        result = _to_ri(x)

        assert not torch.is_complex(result)
        assert result.shape[-1] == 2

    def test_shape_preservation(self):
        """Test that shape is preserved except last dimension."""
        x = torch.randn(2, 3, 4, 5, dtype=torch.complex64)

        result = _to_ri(x)

        assert result.shape[:-1] == x.shape
        assert result.shape[-1] == 2


class TestFFT2C:
    """Test centered 2D FFT."""

    def test_fft2c_basic(self):
        """Test basic FFT2C operation."""
        x = torch.randn(2, 3, 4, dtype=torch.complex64)

        result = fft2c(x)

        assert torch.is_complex(result)
        assert result.shape == x.shape

    def test_fft2c_real_input(self):
        """Test FFT2C with real input."""
        x = torch.randn(2, 4, 4)

        result = fft2c(x)

        assert torch.is_complex(result)

    def test_fft2c_normalization(self):
        """Test FFT2C uses orthonormal normalization."""
        x = torch.ones(1, 4, 4, dtype=torch.complex64)

        result = fft2c(x)

        # Should produce a normalized output
        assert torch.is_complex(result)

    def test_fft2c_energy_preservation_approx(self):
        """Test that FFT energy is approximately preserved."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64)

        kspace = fft2c(x)

        # Energy should be approximately equal (Parseval's theorem)
        x_energy = torch.sum(torch.abs(x) ** 2)
        k_energy = torch.sum(torch.abs(kspace) ** 2)

        # With orthonormal norm, should be equal
        assert torch.allclose(x_energy, k_energy, rtol=1e-5)

    def test_fft2c_batch_processing(self):
        """Test FFT2C with batch of images."""
        batch_size = 4
        x = torch.randn(batch_size, 16, 16, dtype=torch.complex64)

        result = fft2c(x)

        assert result.shape == x.shape


class TestIFFT2C:
    """Test centered 2D inverse FFT."""

    def test_ifft2c_basic(self):
        """Test basic IFFT2C operation."""
        k = torch.randn(2, 3, 4, dtype=torch.complex64)

        result = ifft2c(k)

        assert torch.is_complex(result)
        assert result.shape == k.shape

    def test_ifft2c_real_input(self):
        """Test IFFT2C with real input."""
        k = torch.randn(2, 4, 4)

        result = ifft2c(k)

        assert torch.is_complex(result)

    def test_fft_ifft_roundtrip(self):
        """Test FFT->IFFT roundtrip."""
        x_orig = torch.randn(2, 8, 8, dtype=torch.complex64)

        kspace = fft2c(x_orig)
        x_recon = ifft2c(kspace)

        # Should recover original image
        assert torch.allclose(x_orig, x_recon, rtol=1e-5, atol=1e-7)

    def test_ifft2c_batch_processing(self):
        """Test IFFT2C with batch of k-spaces."""
        batch_size = 4
        k = torch.randn(batch_size, 16, 16, dtype=torch.complex64)

        result = ifft2c(k)

        assert result.shape == k.shape


class TestFFT2CMasked:
    """Test masked FFT2C operation."""

    def test_fft2c_masked_with_mask(self):
        """Test FFT2C with sampling mask."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64)
        mask = torch.ones(2, 8, 8)
        mask[:, ::2, :] = 0  # Undersample every other row

        result = fft2c_masked(x, mask)

        assert torch.is_complex(result)
        assert result.shape == x.shape

    def test_fft2c_masked_without_mask(self):
        """Test FFT2C with None mask (equivalent to full sampling)."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64)

        result = fft2c_masked(x, None)

        # Should be equivalent to fft2c
        expected = fft2c(x)

        assert torch.allclose(result, expected, rtol=1e-5)

    def test_fft2c_masked_full_sampling(self):
        """Test FFT2C with full sampling mask."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64)
        mask = torch.ones(2, 8, 8)  # Full sampling

        result = fft2c_masked(x, mask)

        expected = fft2c(x)

        assert torch.allclose(result, expected, rtol=1e-5)

    def test_fft2c_masked_no_sampling(self):
        """Test FFT2C with zero mask (no sampling)."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64)
        mask = torch.zeros(2, 8, 8)

        result = fft2c_masked(x, mask)

        # Result should be zero everywhere
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-7)

    def test_fft2c_masked_undersampling_factors(self):
        """Test FFT2C with various undersampling factors."""
        x = torch.randn(1, 16, 16, dtype=torch.complex64)

        for factor in [1, 2, 4, 8]:
            # Create undersampling mask
            mask = torch.zeros(1, 16, 16)
            mask[:, ::factor, :] = 1

            result = fft2c_masked(x, mask)

            # Should still be complex
            assert torch.is_complex(result)


class TestFFTEdgeCases:
    """Test edge cases for FFT operations."""

    def test_fft_single_element(self):
        """Test FFT with single element."""
        x = torch.randn(1, 1, 1, dtype=torch.complex64)

        result = fft2c(x)

        assert torch.is_complex(result)

    def test_fft_small_image(self):
        """Test FFT with very small image."""
        x = torch.randn(1, 2, 2, dtype=torch.complex64)

        result = fft2c(x)

        assert result.shape == x.shape

    def test_fft_large_image(self):
        """Test FFT with large image."""
        x = torch.randn(1, 256, 256, dtype=torch.complex64)

        result = fft2c(x)

        assert result.shape == x.shape

    def test_fft_non_square_image(self):
        """Test FFT with non-square images."""
        x = torch.randn(2, 16, 32, dtype=torch.complex64)

        result = fft2c(x)

        assert result.shape == x.shape

    def test_fft_power_of_two_not_required(self):
        """Test FFT works with non-power-of-two dimensions."""
        x = torch.randn(1, 15, 17, dtype=torch.complex64)

        result = fft2c(x)

        assert result.shape == x.shape


class TestFFTNumericalAccuracy:
    """Test numerical accuracy of FFT operations."""

    def test_fft_linearity(self):
        """Test FFT linearity: FFT(a*x + b*y) = a*FFT(x) + b*FFT(y).

        Seeded: the inputs were unseeded and `rtol=1e-5` is checked against a
        default `atol=1e-8`, so a draw where `a*x + b*y` nearly cancels in a bin
        fails on complex64 rounding alone. Observed failing once in eight runs
        when an unrelated test changed the global RNG stream. Pinning the draw
        keeps the tolerance honest; widening it would hide a real regression.
        """
        torch.manual_seed(20260921)
        x = torch.randn(2, 8, 8, dtype=torch.complex64)
        y = torch.randn(2, 8, 8, dtype=torch.complex64)
        a = 2.5
        b = 1.3

        # Compute FFT of linear combination
        result = fft2c(a * x + b * y)

        # Compute linear combination of FFTs
        expected = a * fft2c(x) + b * fft2c(y)

        assert torch.allclose(result, expected, rtol=1e-5)

    def test_parseval_theorem(self):
        """Test Parseval's theorem: sum(|x|^2) = sum(|FFT(x)|^2)."""
        x = torch.randn(2, 16, 16, dtype=torch.complex64)

        kspace = fft2c(x)

        energy_spatial = torch.sum(torch.abs(x) ** 2)
        energy_frequency = torch.sum(torch.abs(kspace) ** 2)

        # Should be equal with orthonormal FFT
        assert torch.allclose(energy_spatial, energy_frequency, rtol=1e-5)

    def test_shifting_property(self):
        """Test FFT shifting property."""
        x = torch.randn(1, 16, 16, dtype=torch.complex64)

        # Original FFT
        fft_orig = fft2c(x)

        # Shifted FFT (with ifftshift/fftshift)
        fft_shifted = torch.fft.fftshift(fft_orig, dim=(-2, -1))

        # Should be the same concept (testing implementation)
        assert torch.is_complex(fft_shifted)


class TestFFTPerformance:
    """Test FFT performance characteristics."""

    def test_fft_deterministic_output(self):
        """Test that FFT produces deterministic output."""
        x = torch.randn(2, 16, 16, dtype=torch.complex64)

        result1 = fft2c(x)
        result2 = fft2c(x)

        assert torch.equal(result1, result2)

    def test_fft_gradient_propagation(self):
        """Test that gradients propagate through FFT."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64, requires_grad=True)

        result = fft2c(x)
        loss = torch.sum(torch.abs(result) ** 2)
        loss.backward()

        assert x.grad is not None
        assert not torch.all(x.grad == 0)

    def test_ifft_gradient_propagation(self):
        """Test that gradients propagate through IFFT."""
        k = torch.randn(2, 8, 8, dtype=torch.complex64, requires_grad=True)

        result = ifft2c(k)
        loss = torch.sum(torch.abs(result) ** 2)
        loss.backward()

        assert k.grad is not None


class TestFFTDeviceHandling:
    """Test FFT device handling."""

    def test_fft_cpu_device(self):
        """Test FFT on CPU."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64, device="cpu")

        result = fft2c(x)

        assert result.device == x.device

    # @# pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.gpu
    def test_fft_cuda_device(self):
        """Test FFT on CUDA."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64, device="cuda")

        result = fft2c(x)

        assert result.device == x.device

    def test_fft_device_mismatch_handling(self):
        """Test handling of device mismatches."""
        x = torch.randn(2, 8, 8, dtype=torch.complex64, device="cpu")

        # FFT should work regardless
        result = fft2c(x)

        assert result is not None


# --- coil_combine selector (Task 3) ---
import pytest  # noqa: E402


def _imgs(c=4):
    torch.manual_seed(0)
    return torch.complex(torch.randn(1, c, 16, 16), torch.randn(1, c, 16, 16))


def test_rss_combine_shape_and_realness():
    out = coil_combine(_imgs(), method="rss")
    assert out.shape == (1, 1, 16, 16) and out.dtype == torch.float32


def test_sense_combine_uses_smaps():
    imgs = _imgs()
    smaps = _imgs()
    out = coil_combine(imgs, method="sense", smaps=smaps)
    assert out.shape == (1, 1, 16, 16)


def test_sense_combine_has_roemer_denominator():
    """With coil images I_c = S_c (object x == 1), the Roemer combine recovers 1.

    Regression: without the 1/sum|S_c|^2 denominator the result would be
    sum_c|S_c|^2 (the matched-filter numerator), not the unbiased estimate.
    """
    torch.manual_seed(0)
    smaps = torch.complex(torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))
    out = coil_combine(smaps, method="sense", smaps=smaps)
    assert torch.allclose(out, torch.ones_like(out), atol=1e-5)


def test_sense_without_smaps_raises():
    with pytest.raises(ValueError, match=r"sense.*smaps"):
        coil_combine(_imgs(), method="sense", smaps=None)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match=r"Unknown.*combine"):
        coil_combine(_imgs(), method="bogus")


@pytest.mark.parametrize("n", [7, 8, 9, 16])
def test_fft2c_puts_dc_at_the_centre_for_both_parities(n: int) -> None:
    """A constant image must transform to a single DC bin at index ``n // 2``.

    fft2c used ``fftshift`` where ``ifftshift`` was needed. The two agree on EVEN
    lengths, so the round-trip stayed exact and every even-sized test passed —
    but on ODD lengths DC landed one index off, and no test asserted its absolute
    position. Anything reading a k-space coordinate (masks, ACS crops, phase
    ramps) was silently mis-centred on odd grids.
    """
    k = fft2c(torch.ones(n, n, dtype=torch.complex64))
    peak = int(torch.argmax(k.abs()))
    assert (peak // n, peak % n) == (n // 2, n // 2)


@pytest.mark.parametrize("n", [7, 8, 9, 16])
def test_fft2c_of_centred_delta_has_zero_phase(n: int) -> None:
    """A delta at the image centre is the zero-phase (flat) spectrum."""
    x = torch.zeros(n, n, dtype=torch.complex64)
    x[n // 2, n // 2] = 1.0
    assert float(fft2c(x).angle().abs().max()) < 1e-5


class TestOneDimensionalHelpers:
    """fft1c / ifft1c and the uncentered helpers: the readout-axis pair (2026-09-03)."""

    @pytest.mark.parametrize("n", [16, 17])
    def test_round_trip_even_and_odd(self, n):
        from spectramr.infrastructure.physics.fft_ops import fft1c, ifft1c

        x = torch.randn(2, 3, 8, n, dtype=torch.complex64)
        assert torch.allclose(ifft1c(fft1c(x)), x, atol=1e-5)
        assert torch.allclose(fft1c(ifft1c(x, dim=-2), dim=-2), x, atol=1e-5)

    def test_matches_the_inline_spelling_the_operator_used(self):
        # The operator spelled ifftshift(ifft(fftshift(k))) inline; on an even
        # axis the two shifts agree, so the helper reproduces it exactly.
        from spectramr.infrastructure.physics.fft_ops import ifft1c

        k = torch.randn(2, 4, 8, 16, dtype=torch.complex64)
        inline = torch.fft.ifftshift(
            torch.fft.ifft(torch.fft.fftshift(k, dim=-1), dim=-1, norm="ortho"), dim=-1
        )
        assert torch.allclose(ifft1c(k), inline, atol=1e-6)

    def test_dc_of_a_constant_signal_sits_at_the_centre_index(self):
        from spectramr.infrastructure.physics.fft_ops import fft1c

        n = 17
        k = fft1c(torch.ones(1, 1, 4, n, dtype=torch.complex64))
        assert k[..., n // 2].abs().min() > 1.0
        mask = torch.ones(n, dtype=torch.bool)
        mask[n // 2] = False
        assert k[..., mask].abs().max() < 1e-5

    def test_dim_argument_transforms_only_that_axis(self):
        from spectramr.infrastructure.physics.fft_ops import fft1c

        x = torch.randn(1, 1, 8, 16, dtype=torch.complex64)
        k = fft1c(x, dim=-2)
        assert torch.allclose(k.abs().pow(2).sum(dim=-2), x.abs().pow(2).sum(dim=-2), atol=1e-4)

    def test_uncentered_helpers_are_torch_fft_with_ortho_norm(self):
        from spectramr.infrastructure.physics.fft_ops import (
            fft1_uncentered,
            fft2_uncentered_last2,
            ifft1_uncentered,
            ifft2_uncentered_last2,
        )

        x = torch.randn(2, 8, 16, dtype=torch.complex64)
        assert torch.allclose(fft1_uncentered(x), torch.fft.fft(x, dim=-1, norm="ortho"), atol=1e-6)
        assert torch.allclose(ifft1_uncentered(fft1_uncentered(x)), x, atol=1e-5)
        assert torch.allclose(
            fft2_uncentered_last2(x), torch.fft.fft2(x, dim=(-2, -1), norm="ortho"), atol=1e-6
        )
        assert torch.allclose(ifft2_uncentered_last2(fft2_uncentered_last2(x)), x, atol=1e-5)

    def test_real_imag_input_is_promoted_like_the_2d_helpers(self):
        from spectramr.infrastructure.physics.fft_ops import fft1c

        assert fft1c(torch.randn(1, 2, 8, 16)).is_complex()

    def test_exported_in_the_ops_table(self):
        from spectramr.infrastructure.physics.fft_ops import get_fft_ops

        names = {
            "fft1c",
            "ifft1c",
            "fft1_uncentered",
            "ifft1_uncentered",
            "fft2_uncentered_last2",
            "ifft2_uncentered_last2",
        }
        assert names <= set(get_fft_ops())


class TestTheDynamoFence:
    """`fft2c`/`ifft2c` are fenced out of every compiled graph.

    Inductor cannot generate code for complex operators: it routes each one to
    an eager fallback and warns **once per process**, which on a cluster is
    indistinguishable from silence. Fencing the SSOT is what lets an arm declare
    `compile.allow_complex` honestly -- the compiled regions provably hold no
    complex tensors rather than hopefully so.

    The fence is applied at import and unconditionally, so it is paid by every
    arm including the ones that never compile. Measured on this machine's GPU at
    8x1x320x320: +1.4 us/call, +0.1%.
    """

    @pytest.mark.parametrize("fn", [fft2c, ifft2c], ids=["fft2c", "ifft2c"])
    def test_the_fence_is_applied(self, fn):
        """`torch._dynamo.disable` wraps with functools.wraps, so a fenced
        function carries `__wrapped__` and an unfenced one does not."""
        assert hasattr(fn, "__wrapped__"), f"{fn.__name__} is not fenced"

    @pytest.mark.parametrize("fn", [fft2c, ifft2c], ids=["fft2c", "ifft2c"])
    def test_the_fence_preserves_the_identity(self, fn):
        """A fence that swapped the function out would be a correctness bug, not
        a performance one -- which is why `dynamo_disable` checks `__name__`
        rather than `callable()` before returning the wrapper."""
        assert fn.__name__ == fn.__wrapped__.__name__

    def test_the_fence_does_not_change_the_numbers(self):
        """The centering and `norm="ortho"` contract is what this module is for
        (non-negotiable 2); a decorator must not perturb it."""
        x = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
        assert torch.allclose(fft2c(x), fft2c.__wrapped__(x))
        assert torch.allclose(ifft2c(x), ifft2c.__wrapped__(x))

    def test_round_trip_survives_the_fence(self):
        x = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
        assert torch.allclose(ifft2c(fft2c(x)), x, atol=1e-5)


class TestSenseAdjointNormalize:
    """``sense_adjoint(normalize=...)``: matched filter vs Roemer estimate.

    The flag exists because ``A^H`` returns ``(sum_c |S_c|^2) * m``, not ``m``.
    That shading is correct inside a physics expression and wrong in a readout or
    a fidelity term, where it silently weights the image by the coil intensity
    profile.
    """

    @staticmethod
    def _phantom(shaded: bool, seed: int = 0):
        """``(kspace, smaps, m)`` for coil images that are exactly ``S_c * m``."""
        torch.manual_seed(seed)
        b, c, h, w = 2, 4, 16, 16
        m = torch.randn(b, 1, h, w, dtype=torch.complex64)
        s = torch.randn(b, c, h, w, dtype=torch.complex64)
        s = s / s.abs().pow(2).sum(1, keepdim=True).sqrt()  # unit RSS
        if shaded:
            s = s * (0.3 + 0.7 * torch.rand(b, 1, h, w))
        return fft2c(s * m), s, m

    def test_roemer_recovers_the_magnetization_through_shaded_maps(self):
        """The property the matched filter does NOT have."""
        k, s, m = self._phantom(shaded=True)
        assert torch.allclose(sense_adjoint(k, s, normalize=True), m, atol=1e-4)

    def test_the_adjoint_is_shaded_by_the_same_maps(self):
        """The planted counterpart: without the divide the answer is not ``m``."""
        k, s, m = self._phantom(shaded=True)
        assert not torch.allclose(sense_adjoint(k, s), m, atol=1e-2)

    def test_the_default_is_the_adjoint_unchanged(self):
        """68 arms declare a term that routes through here; the default must not
        move them. Bit-identical to the explicit sum, not merely close."""
        k, s, _ = self._phantom(shaded=True)
        expected = (ifft2c(k) * torch.conj(s)).sum(dim=1, keepdim=True)
        assert torch.equal(sense_adjoint(k, s), expected)

    def test_the_support_floor_bounds_the_out_of_support_amplification(self):
        """Planted violation: a dead strip in the maps is where a normalized
        combine divides noise by nothing. ``coil_combine_sense`` owns the floor;
        ``min_support_frac=0.0`` restores the unprotected divide and must blow up.
        """
        k, s, _ = self._phantom(shaded=True)
        s = s.clone()
        s[..., :4, :] *= 1e-4
        noisy = fft2c(ifft2c(k) + 0.01 * torch.randn_like(k))
        floored = sense_adjoint(noisy, s, normalize=True).abs().max()
        unprotected = sense_adjoint(noisy, s, normalize=True, min_support_frac=0.0).abs().max()
        assert unprotected > 20 * floored

    def test_coil_combine_sense_is_the_magnitude_of_the_normalized_adjoint(self):
        """One owner: the two entry points differ only in domain and in ``abs``."""
        k, s, _ = self._phantom(shaded=True)
        combined = coil_combine(ifft2c(k), method="sense", smaps=s)
        assert torch.allclose(combined, sense_adjoint(k, s, normalize=True).abs(), atol=1e-6)


class TestCentredFreqs:
    @pytest.mark.parametrize("n", [8, 9, 64, 65])
    def test_zero_on_the_dc_sample_and_spacing_one_over_n(self, n):
        from spectramr.infrastructure.physics.fft_ops import centred_freqs

        f = centred_freqs(n)
        assert f[n // 2] == 0.0
        assert torch.allclose(f[1:] - f[:-1], torch.full((n - 1,), 1.0 / n))

    @pytest.mark.parametrize("n", [64, 65])
    def test_phase_ramp_is_an_exact_integer_shift(self, n):
        from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c

        x = torch.randn(1, 1, n, n, dtype=torch.complex64)
        ramp = torch.exp(-2j * torch.pi * centred_freqs(n).view(1, 1, 1, -1) * 7)
        assert torch.allclose(ifft2c(fft2c(x) * ramp), torch.roll(x, 7, dims=-1), atol=1e-5)


class TestSpatialDimsAndAmp:
    def test_spatial_dims_is_layout_agnostic(self):
        from spectramr.infrastructure.physics.fft_ops import spatial_dims

        assert spatial_dims(torch.zeros(2, 1, 4, 5)) == (2, 3)
        assert spatial_dims(torch.zeros(2, 1, 3, 4, 5)) == (2, 3, 4)
        for shape in [(4,), (2, 4), (2, 1, 3, 4, 5, 6)]:
            with pytest.raises(ValueError):
                spatial_dims(torch.zeros(*shape))

    @pytest.mark.parametrize(
        "device_type",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
            ),
        ],
    )
    def test_fftnc_under_autocast_is_complex64(self, monkeypatch, device_type):
        """The guard switches off the autocast of the tensor's own device type.

        A guard hardcoded to ``"cuda"`` left a CPU autocast running, so the FFT region was not
        fp32 on CPU; the ``cpu`` case is the one that guard never covered.
        """
        from spectramr.infrastructure.physics import fft_ops

        seen: list[bool] = []

        def spy(fn):
            def wrapper(*a, **kw):
                seen.append(torch.is_autocast_enabled(device_type))
                return fn(*a, **kw)

            return wrapper

        monkeypatch.setattr(fft_ops.torch.fft, "fftn", spy(torch.fft.fftn))
        monkeypatch.setattr(fft_ops.torch.fft, "ifftn", spy(torch.fft.ifftn))
        x = torch.randn(1, 2, 4, 6, 8, device=device_type)
        ref = fft_ops.fftnc(x)
        seen.clear()
        with torch.autocast(device_type, dtype=torch.bfloat16):
            k = fft_ops.fftnc(x)
            back = fft_ops.ifftnc(k)
        assert seen == [False, False]
        assert k.dtype == back.dtype == torch.complex64
        assert torch.equal(k, ref)


def _roll_reference_fft2c(x: torch.Tensor, inverse: bool) -> torch.Tensor:
    """The ifftshift/fft/fftshift form that the even-size sign path must match."""
    x = torch.fft.ifftshift(x.to(torch.complex64), dim=(-2, -1))
    transform = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(transform(x, dim=(-2, -1), norm="ortho"), dim=(-2, -1))


@pytest.mark.parametrize("shape", [(2, 4, 2, 2), (2, 4, 64, 80), (1, 8, 127, 128), (2, 3, 33, 40)])
def test_centred_fft2_matches_roll_form_values_and_grads(shape: tuple[int, ...]) -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(*shape, dtype=torch.complex64, generator=gen)
    weight = torch.linspace(0.0, 1.0, shape[-1])
    grads = []
    for fast, ref_inverse in ((fft2c, False), (ifft2c, True)):
        xf = x.clone().requires_grad_(True)
        xr = x.clone().requires_grad_(True)
        out_f = fast(xf)
        out_r = _roll_reference_fft2c(xr, ref_inverse)
        torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-6 * out_r.abs().max().item())
        grads.append(
            (
                torch.autograd.grad((out_f.abs() ** 2 * weight).sum(), xf)[0],
                torch.autograd.grad((out_r.abs() ** 2 * weight).sum(), xr)[0],
            )
        )
    for g_fast, g_ref in grads:
        torch.testing.assert_close(g_fast, g_ref, rtol=1e-4, atol=1e-5 * g_ref.abs().max().item())


@pytest.mark.parametrize("shape", [(2, 4, 8, 16, 16), (2, 3, 16, 15)])
def test_fftnc_matches_roll_form_values_and_grads(shape: tuple[int, ...]) -> None:
    from spectramr.infrastructure.physics.fft_ops import fftnc, ifftnc

    gen = torch.Generator().manual_seed(1)
    x = torch.randn(*shape, dtype=torch.complex64, generator=gen)
    dims = tuple(range(len(shape) - 3 if len(shape) == 5 else len(shape) - 2, len(shape)))
    for fast, inverse in ((fftnc, False), (ifftnc, True)):
        xf = x.clone().requires_grad_(True)
        xr = x.clone().requires_grad_(True)
        out_f = fast(xf)
        z = torch.fft.ifftshift(xr, dim=dims)
        out_r = torch.fft.fftshift(
            (torch.fft.ifftn if inverse else torch.fft.fftn)(z, dim=dims, norm="ortho"), dim=dims
        )
        torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-6 * out_r.abs().max().item())
        torch.testing.assert_close(
            torch.autograd.grad(out_f.abs().pow(2).sum(), xf)[0],
            torch.autograd.grad(out_r.abs().pow(2).sum(), xr)[0],
            rtol=1e-4,
            atol=1e-5 * out_r.abs().max().item(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync-debug mode needs CUDA")
@pytest.mark.parametrize("op", [fft2c, ifft2c])
def test_the_first_centred_fft_of_a_shape_does_not_sync(op):
    """The even-size sign pattern is built on the device, not copied from the host."""
    from spectramr.infrastructure.physics import fft_ops

    x = torch.randn(1, 2, 22, 26, dtype=torch.complex64, device="cuda")
    fft_ops._EVEN_CENTRE_SIGNS.pop(((22, 26), str(x.device)), None)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        op(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("op", [fft2c, ifft2c])
def test_a_shape_first_seen_under_inference_mode_still_trains(op):
    """The cached sign pattern built under ``inference_mode`` must not poison autograd."""
    from spectramr.infrastructure.physics import fft_ops

    fft_ops._EVEN_CENTRE_SIGNS.pop(((18, 22), "cpu"), None)
    with torch.inference_mode():
        op(torch.randn(1, 2, 18, 22, dtype=torch.complex64))
    x = torch.randn(1, 2, 18, 22, dtype=torch.complex64, requires_grad=True)
    op(x).abs().pow(2).sum().backward()
    assert torch.isfinite(x.grad).all()


_SENSE_SIZES = [(16, 16), (15, 17)]


class TestSenseOperatorMaskAndCoils:
    """``sense_forward`` / ``sense_adjoint`` with and without coils and masks.

    ``mask=None`` is fully sampled data; an all-ones mask must equal it exactly.
    """

    @staticmethod
    def _case(hw, coils=4):
        g = torch.Generator().manual_seed(0)
        c = lambda *s: torch.complex(torch.randn(*s, generator=g), torch.randn(*s, generator=g))  # noqa: E731
        x, smaps, k = c(2, 1, *hw), c(2, coils, *hw), c(2, coils, *hw)
        mask = (torch.rand(1, 1, *hw, generator=g) > 0.5).float()
        return x, smaps, k, mask

    @pytest.mark.parametrize("hw", _SENSE_SIZES, ids=str)
    def test_forward_multicoil(self, hw) -> None:
        x, smaps, _, mask = self._case(hw)
        full = fft2c(x * smaps)
        assert torch.equal(sense_forward(x, smaps, None), full)
        assert torch.equal(sense_forward(x, smaps, mask), full * mask)
        assert torch.equal(sense_forward(x, smaps, torch.ones_like(mask)), full)

    @pytest.mark.parametrize("hw", _SENSE_SIZES, ids=str)
    def test_adjoint_multicoil(self, hw) -> None:
        _, smaps, k, mask = self._case(hw)
        combine = lambda kk: (ifft2c(kk) * smaps.conj()).sum(1, keepdim=True)  # noqa: E731
        assert torch.equal(sense_adjoint(k, smaps, None), combine(k))
        assert torch.equal(sense_adjoint(k, smaps, mask), combine(k * mask))
        assert torch.equal(sense_adjoint(k, smaps, torch.ones_like(mask)), combine(k))

    @pytest.mark.parametrize("hw", _SENSE_SIZES, ids=str)
    def test_single_coil_with_and_without_mask(self, hw) -> None:
        x, _, _, mask = self._case(hw)
        k = fft2c(x)
        assert torch.equal(sense_forward(x, None, None), k)
        assert torch.equal(sense_forward(x, None, mask), k * mask)
        assert torch.equal(sense_adjoint(k, None, None), ifft2c(k))
        assert torch.equal(sense_adjoint(k, None, mask), ifft2c(k * mask))

    @pytest.mark.parametrize("hw", _SENSE_SIZES, ids=str)
    @pytest.mark.parametrize("masked", [False, True], ids=["full", "masked"])
    def test_adjoint_identity(self, hw, masked) -> None:
        """``<A x, y> == <x, A^H y>`` for the multi-coil operator."""
        x, smaps, y, mask = self._case(hw)
        m = mask if masked else None
        lhs = torch.vdot(sense_forward(x, smaps, m).flatten(), y.flatten())
        rhs = torch.vdot(x.flatten(), sense_adjoint(y, smaps, m).flatten())
        assert torch.allclose(lhs, rhs, rtol=1e-5, atol=1e-5 * lhs.abs().item())

    def test_image_channels_must_be_one_or_one_per_coil(self) -> None:
        _, smaps, _, _ = self._case((8, 8), coils=4)
        torch.manual_seed(0)
        per_coil = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
        assert sense_forward(per_coil, smaps).shape == (2, 4, 8, 8)
        with pytest.raises(ValueError, match=r"3 channels for 4 coils"):
            sense_forward(torch.randn(2, 3, 8, 8, dtype=torch.complex64), smaps)
        single_map = smaps[:, :1]
        with pytest.raises(ValueError, match=r"4 channels for 1 coils"):
            sense_forward(per_coil, single_map)
        with pytest.raises(ValueError, match="same rank"):
            sense_forward(per_coil[:, :1], smaps[0])  # (B, 1, H, W) image, (C, H, W) maps
@pytest.mark.parametrize("size", [(32, 32), (33, 27)], ids=["even", "odd"])
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("coils", [4, None])
def test_the_shift_free_normal_equals_adjoint_of_forward(size, masked, coils) -> None:
    """The centring shifts cancel around a circular convolution; a non-binary mask squares."""
    from spectramr.infrastructure.physics.fft_ops import (
        normal_weight,
        sense_adjoint,
        sense_forward,
        sense_normal,
    )

    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 1, *size, dtype=torch.complex64, generator=g)
    maps = None if coils is None else torch.randn(2, coils, *size, dtype=torch.complex64, generator=g)
    mask = torch.rand(2, 1, 1, size[1], generator=g) if masked else None
    expected = sense_adjoint(sense_forward(x, maps, mask), maps, mask)
    torch.testing.assert_close(sense_normal(x, maps, normal_weight(mask)), expected, rtol=0, atol=2e-5)


def test_the_shift_free_normal_refuses_per_coil_images() -> None:
    from spectramr.infrastructure.physics.fft_ops import sense_normal

    with pytest.raises(ValueError, match=r"\[B, 1, H, W\]"):
        sense_normal(torch.zeros(1, 4, 8, 8, dtype=torch.complex64), None, None)


# The FFT follows its input: double stays double, everything else runs in complex64.
_PUBLIC_FFTS = ("fft2c", "ifft2c", "fft1c", "ifft1c", "fft1_uncentered", "ifft1_uncentered",
                "fft2_uncentered_last2", "ifft2_uncentered_last2", "fftnc", "ifftnc")


def _fft(name: str):
    from spectramr.infrastructure.physics import fft_ops

    return getattr(fft_ops, name)


@pytest.mark.parametrize("name", _PUBLIC_FFTS)
@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (torch.complex128, torch.complex128),
        (torch.float64, torch.complex128),
        (torch.complex64, torch.complex64),
        (torch.float32, torch.complex64),
        (torch.float16, torch.complex64),
        (torch.bfloat16, torch.complex64),
    ],
)
@pytest.mark.parametrize("size", [(8, 6), (7, 5)])
def test_fft_output_dtype_follows_the_input(name, dtype, expected, size) -> None:
    x = torch.randn(2, 3, *size, dtype=torch.complex128 if dtype.is_complex else torch.float64)
    assert _fft(name)(x.to(dtype)).dtype == expected


@pytest.mark.parametrize("name", _PUBLIC_FFTS)
@pytest.mark.parametrize("size", [(8, 6), (7, 5)])
def test_real_float32_is_the_complex64_path_bit_for_bit(name, size) -> None:
    # The default run: float32 data takes exactly the complex64 computation it always did.
    x = torch.randn(2, 3, *size, generator=torch.Generator().manual_seed(0))
    out = _fft(name)(x)
    assert out.dtype == torch.complex64
    assert torch.equal(out, _fft(name)(x.to(torch.complex64)))


@pytest.mark.parametrize("size", [(16, 16), (15, 17)])
def test_double_precision_round_trip_adjoint_and_parseval(size) -> None:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, *size, dtype=torch.complex128, generator=g)
    y = torch.randn(2, 4, *size, dtype=torch.complex128, generator=g)
    k = fft2c(x)
    assert k.dtype == torch.complex128
    assert ((ifft2c(k) - x).norm() / x.norm()) < 1e-14
    lhs = torch.vdot(k.flatten(), y.flatten())
    rhs = torch.vdot(x.flatten(), ifft2c(y).flatten())
    assert abs(lhs - rhs) / (x.norm() * y.norm()) < 1e-14
    assert abs(k.norm() - x.norm()) / x.norm() < 1e-14
    reference = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )
    assert torch.allclose(k, reference, rtol=0, atol=1e-13)


def test_even_size_sign_cache_is_kept_per_dtype() -> None:
    from spectramr.infrastructure.physics import fft_ops

    x = torch.randn(1, 1, 10, 12, dtype=torch.complex128)
    fft_ops._centred_fftn_even(x, 2, inverse=False)  # the CUDA path; the host kernel serves CPU
    fft_ops._centred_fftn_even(x.to(torch.complex64), 2, inverse=False)
    signs = {key[2]: value[0].dtype for key, value in fft_ops._EVEN_CENTRE_SIGNS.items() if key[0] == (10, 12)}
    assert signs == {torch.float64: torch.float64, torch.float32: torch.float32}


def _torch_centred(x: torch.Tensor, inverse: bool) -> torch.Tensor:
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    y = f(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho")
    return torch.fft.fftshift(y, dim=(-2, -1))


@pytest.mark.parametrize(("dtype", "tol"), [(torch.complex64, 2e-7), (torch.complex128, 1e-15)])
@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (1, 2, 7, 9), (5, 6)])
def test_the_host_kernel_centres_and_scales_like_torch_fft(dtype, tol, shape) -> None:
    """Drift of the host kernel from the torch path: ~1e-7 relative in complex64, ~4e-16 in complex128."""
    x = torch.randn(*shape, dtype=dtype)
    for got, inverse in ((fft2c(x), False), (ifft2c(x), True)):
        ref = _torch_centred(x, inverse)
        assert got.dtype == dtype
        assert float((got - ref).abs().max() / ref.abs().max()) < max(tol, 4 * torch.finfo(dtype).eps)


def test_the_host_kernel_fires_on_cpu_and_never_on_a_graph(monkeypatch) -> None:
    from spectramr.infrastructure.physics import fft_ops

    seen: list[str] = []
    for name in ("fft2c_into", "ifft2c"):
        real = getattr(fft_ops._native, name)
        monkeypatch.setattr(
            fft_ops._native, name, lambda *a, _n=name, _r=real: seen.append(_n) or _r(*a)
        )
    x = torch.randn(2, 4, 4, dtype=torch.complex64)
    fft2c(x)
    ifft2c(x)
    assert seen == ["fft2c_into", "ifft2c"]
    g = x.clone().requires_grad_()
    fft2c(g).abs().sum().backward()
    ifft2c(g)
    assert seen == ["fft2c_into", "ifft2c"] and g.grad is not None
    assert not fft_ops._host_fft_serves(torch.empty(1, device="meta"))


def test_the_host_kernel_steps_aside_under_torch_func_and_forward_ad() -> None:
    """jvp/vjp trace through torch.fft; a host kernel would drop the tangent (NaN in the LRJS metric)."""
    x = torch.randn(1, 4, 4, dtype=torch.complex64)
    _, jv = torch.func.jvp(fft2c, (x,), (x,))
    assert torch.allclose(jv, fft2c(x), atol=1e-5)
    _, vjp = torch.func.vjp(ifft2c, x)
    assert torch.isfinite(vjp(x)[0]).all()
