"""Tests for realistic-degradation transforms.

Targets ``spectramr.data.plane.project.realistic_degradations``:

- ``AbsoluteSigmaRicianNoise``: Gaussian-real + Gaussian-imag → magnitude pipeline
- ``MotionBlur3D``: depth-wise grouped 3D conv
- ``KSpaceUndersampling``: 3 patterns, all preserve centre region
- Functional helpers: ``undersample_kspace``, ``apply_motion_blur_3d``

We do not exercise ``ElasticDeformation3D`` or
``RealisticDegradationPipeline`` here — they compose the primitives
above and are covered in the integration tier.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.realistic_degradations import RandomB0Distortion

pytestmark = pytest.mark.usefixtures("plane_draws")

# ---------------------------------------------------------------------------
# AbsoluteSigmaRicianNoise
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# MotionBlur3D
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# KSpaceUndersampling
# ---------------------------------------------------------------------------












# ---------------------------------------------------------------------------
# Functional helpers
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# RandomB0Distortion — TDA-001 regression
# ---------------------------------------------------------------------------




# ── Sampling-grid correctness (identity, axis order) ─────────────────────────


class TestWarpGridIdentity:
    """Zero field must be the exact identity on a non-cubic (D, H, W) volume."""

    SHAPE = (4, 6, 8)

    def _vol(self):
        return torch.rand(1, 2, *self.SHAPE)

    def test_random_b0_tio_round_trip_strength_zero(self):
        data = torch.rand(1, 8, 6, 4)  # TorchIO (C, W, H, D), non-cubic
        subject = tio.Subject(img=tio.ScalarImage(tensor=data.clone()))
        out = RandomB0Distortion(max_displacement=0.0, p=1.0)(subject)["img"].data
        torch.testing.assert_close(out, data, atol=1e-6, rtol=0)


def test_random_b0_distortion_leaves_excluded_target_untouched() -> None:
    """The warp is an artefact of the degraded scan; the clean target must stay put."""
    torch.manual_seed(0)
    transform = RandomB0Distortion(max_displacement=2.0, p=1.0, exclude=("target",))
    vol = torch.rand(1, 16, 16, 2)
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=vol.clone()), target=tio.ScalarImage(tensor=vol.clone())
    )
    out = transform(subject)
    assert torch.equal(out["target"].data, vol)
    assert not torch.equal(out["input"].data, vol)


def test_random_b0_distortion_draws_one_field_per_subject() -> None:
    """Two copies of the same scan get the same warp, so they stay registered."""
    torch.manual_seed(0)
    transform = RandomB0Distortion(max_displacement=2.0, p=1.0)
    vol = torch.rand(1, 16, 16, 2)
    subject = tio.Subject(
        image=tio.ScalarImage(tensor=vol.clone()), input=tio.ScalarImage(tensor=vol.clone())
    )
    out = transform(subject)
    assert torch.equal(out["image"].data, out["input"].data)
    assert not torch.equal(out["input"].data, vol)


def test_undersampling_matches_legacy_shifted_fft_formula() -> None:
    """The centred-helper path reproduces the legacy fftshift/ifftshift formula."""
    from spectramr.infrastructure.physics.fft_ops import (
        fft_volume_full3d_uncentered,
        fftnc,
        ifft_volume_full3d_uncentered,
        ifftnc,
    )

    def legacy(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k = torch.fft.fftshift(fft_volume_full3d_uncentered(x), dim=(-3, -2, -1))
        k = torch.fft.ifftshift(k * mask, dim=(-3, -2, -1))
        return ifft_volume_full3d_uncentered(k)

    torch.manual_seed(0)
    for shape in [(1, 1, 8, 8, 8), (1, 2, 7, 9, 6)]:
        x = torch.rand(shape)
        mask = (torch.rand(shape) < 0.5).float()
        c = [s // 2 for s in shape[-3:]]
        mask[..., c[0] - 1 : c[0] + 2, c[1] - 1 : c[1] + 2, c[2] - 1 : c[2] + 2] = 1.0
        ref = legacy(x, mask)
        got = ifftnc(fftnc(x, dims=(-3, -2, -1)) * mask, dims=(-3, -2, -1)).real
        assert torch.allclose(got, ref, atol=1e-5)
