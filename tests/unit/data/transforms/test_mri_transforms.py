"""Tests for the phase-preserving percentile normalizer.

``ComplexNormalization`` was removed: ``normalize_percentile(..., clamp=False)`` is the
one owner of robust-percentile scaling. These tests pin the contract it carried:
no device change, the peak magnitude shrinks, and the complex phase is unchanged.
"""

from __future__ import annotations

import torch

from spectramr.data.normalization.image_math import normalize_percentile


class TestPercentileNormalizationPreservesPhase:
    def test_stays_on_device_and_reduces_magnitude(self) -> None:
        torch.manual_seed(0)
        data = torch.rand(2, 16, 16) * 255.0

        out, scale = normalize_percentile(data, percentile=0.99, clamp=False)

        assert out.device == data.device
        assert out.shape == data.shape
        assert scale > 1.0
        mag_in = (data[0:1] ** 2 + data[1:2] ** 2).sqrt().max()
        mag_out = (out[0:1] ** 2 + out[1:2] ** 2).sqrt().max()
        assert mag_out < mag_in

    def test_preserves_phase(self) -> None:
        torch.manual_seed(1)
        data = torch.randn(1, 16, 16, dtype=torch.complex64) * 200.0

        out, _ = normalize_percentile(data, percentile=0.99, clamp=False)

        assert torch.is_complex(out)
        torch.testing.assert_close(torch.angle(out), torch.angle(data), rtol=1e-5, atol=1e-5)
