"""SPEC-LIFECYCLE-001 D8: slice-profile adjoint characterization (green) and the pair's plants."""

import pytest
import torch

from spectramr.data.plane.project.slice_profile import SliceProfileTransform
from spectramr.infrastructure.physics.degradations.blocks.slice_physics import (
    convolve_along_slices,
    slice_profile_kernel,
)
from spectramr.infrastructure.physics.resolution_adjoint import (
    adjoint_dot_test,
    kspace_downsample,
    zero_pad,
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs() / torch.maximum(a.abs(), b.abs()))






@pytest.mark.parametrize("length", [4, 20])
def test_the_transform_refuses_an_even_kernel_that_would_not_be_adjoint(length):
    # Rewritten 2026-11-28: the even-kernel defect (0.23 / 0.76 dot-test error) is now refused at construction.
    with pytest.raises(ValueError, match="must be odd"):
        SliceProfileTransform(profile="gauss", kernel_length=length)


@pytest.mark.parametrize("kind", ["sinc_gauss", "gauss", "slr"])
def test_the_replicate_padded_blur_is_not_adjoint_to_its_flipped_kernel(kind):
    # Finding: convolve_along_slices pads by replication, so the boundary breaks the pair;
    # measured 1.1e-2 (sinc_gauss), 5.1e-2 (gauss), 7.5e-2 (slr) at length 21.
    g = torch.Generator().manual_seed(0)
    k = torch.tensor(slice_profile_kernel(kind, 2.0, 21), dtype=torch.float64)
    x = torch.randn(1, 1, 12, 5, 6, generator=g, dtype=torch.float64)
    y = torch.randn(1, 1, 12, 5, 6, generator=g, dtype=torch.float64)
    lhs = (convolve_along_slices(x, k) * y).sum()
    rhs = (x * convolve_along_slices(y, k.flip(0))).sum()
    # Pinned so an adjoint use of convolve_along_slices cannot be silent; no consumer uses it so.
    assert 1e-3 < _rel(lhs, rhs) < 1.0


def test_the_downsample_zero_pad_pair_passes_the_dot_test_to_1e_6():
    g = torch.Generator().manual_seed(0)
    err = adjoint_dot_test(
        lambda k: kspace_downsample(k, (8, 12)),
        lambda k: zero_pad(k, (16, 24)),
        (2, 4, 16, 24),
        (2, 4, 8, 12),
        generator=g,
    )
    assert err < 1e-6


def test_a_pair_whose_adjoint_drops_the_crop_is_caught_by_the_dot_test():
    g = torch.Generator().manual_seed(0)
    err = adjoint_dot_test(
        lambda k: kspace_downsample(k, (8, 12)),
        lambda k: 2.0 * zero_pad(k, (16, 24)),
        (2, 4, 16, 24),
        (2, 4, 8, 12),
        generator=g,
    )
    assert err > 1e-2


def test_the_pair_is_exact_inverse_on_the_retained_block_and_validates_sizes():
    k = torch.randn(2, 3, 16, 24, dtype=torch.complex64)
    small = kspace_downsample(k, (7, 10))
    assert torch.equal(kspace_downsample(zero_pad(small, (16, 24)), (7, 10)), small)
    with pytest.raises(ValueError):
        kspace_downsample(k, (17, 24))
    with pytest.raises(ValueError):
        zero_pad(small, (6, 24))
