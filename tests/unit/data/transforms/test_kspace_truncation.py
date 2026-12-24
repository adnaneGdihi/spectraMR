"""``data.sampling.kspace_truncation``: the centre of k-space, same field of view."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.voxel_spacing import NATIVE_MATRIX_KEY, VOXEL_SPACING_KEY
import spectramr.data.plane as tio
from spectramr.data.plane.project.kspace_truncation import KSpaceTruncation
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def _subject(h: int, w: int) -> tio.Subject:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, h, w, 1, generator=g)
    return tio.Subject(
        input=tio.ScalarImage(tensor=x),
        target=tio.ScalarImage(tensor=x.clone()),
        b0_map=tio.ScalarImage(tensor=torch.randn(1, h, w, 1, generator=g)),
    )


def test_kspace_images_are_cropped_and_image_domain_ones_resampled():
    s = KSpaceTruncation((16, 12), kspace_dataset=True)(_subject(32, 24))
    assert tuple(s["input"].shape) == (2, 16, 12, 1)
    assert tuple(s["b0_map"].shape) == (1, 16, 12, 1)
    assert s[NATIVE_MATRIX_KEY].tolist() == [32, 24]


def test_a_non_square_truncation_keeps_h_then_w_like_patch_size():
    s = KSpaceTruncation((64, 32), kspace_dataset=True)(_subject(128, 96))
    assert tuple(s["input"].shape) == (2, 64, 32, 1)
    assert s[NATIVE_MATRIX_KEY].tolist() == [128, 96]


def test_exceeding_the_slice_raises():
    with pytest.raises(ValueError, match="exceeds the in-plane size"):
        KSpaceTruncation((64, 12), kspace_dataset=True)(_subject(32, 24))


def test_image_domain_label_map_is_refused():
    s = _subject(8, 8)
    s["mask"] = tio.LabelMap(tensor=torch.ones(1, 8, 8, 1))
    with pytest.raises(ValueError, match="label map"):
        KSpaceTruncation((4, 4), kspace_dataset=False)(s)










def test_voxel_spacing_and_affine_scale_by_the_matrix_ratio():
    s = _subject(32, 24)
    s[VOXEL_SPACING_KEY] = torch.tensor([1.0, 2.0])
    out = KSpaceTruncation((16, 12), kspace_dataset=True)(s)
    assert out[VOXEL_SPACING_KEY].tolist() == [2.0, 4.0]
    assert out["input"].spacing[:2] == pytest.approx((2.0, 2.0))
