"""The k-space route to coarser voxels, against closed forms on single cosines."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.kspace_resample import resample_inplane_kspace

_N, _M = 96, 32  # source and kept samples; the kept edge is cycle 16


def _wave(n: int, cycles: int) -> torch.Tensor:
    """``2 + cos`` along the rows, sampled at the voxel centres of an ``n``-voxel field of view."""
    x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    return (2.0 + torch.cos(2 * math.pi * cycles * x)).float()[None, :, None].expand(1, n, n)


def _amplitude(image: torch.Tensor, cycles: int) -> float:
    line = image[0, :, image.shape[2] // 2].double()
    return float(2 * torch.fft.fft(line).abs()[cycles] / line.numel())  # test-side reference


@pytest.mark.parametrize("cycles", [3, 10])
def test_a_wave_inside_the_extent_lands_on_the_coarse_voxel_centres(cycles):
    out = resample_inplane_kspace(
        _wave(_N, cycles), (_M, _M), apodization=0.0, return_to_source_grid=False
    )
    # A grid that kept the cropped k-space's own sample positions would be off by 1/3 voxel.
    torch.testing.assert_close(out, _wave(_M, cycles), atol=2e-5, rtol=0)


def test_a_wave_beyond_the_extent_is_removed_not_attenuated():
    out = resample_inplane_kspace(
        _wave(_N, 20), (_M, _M), apodization=0.0, return_to_source_grid=True
    )
    torch.testing.assert_close(out, torch.full_like(out, 2.0), atol=2e-5, rtol=0)


@pytest.mark.parametrize("on_source_grid", [True, False])
def test_the_window_scales_a_wave_by_the_hamming_value_at_its_frequency(on_source_grid):
    cycles, strength = 8, 0.6
    out = resample_inplane_kspace(
        _wave(_N, cycles), (_M, _M), apodization=strength, return_to_source_grid=on_source_grid
    )
    hamming = 0.54 + 0.46 * math.cos(math.pi * cycles / (_M / 2))
    assert _amplitude(out, cycles) == pytest.approx(1 - strength * (1 - hamming), abs=1e-4)
    assert float(out.mean()) == pytest.approx(2.0, abs=1e-4)


def test_an_out_of_range_window_is_refused():
    with pytest.raises(ValueError, match="apodization"):
        resample_inplane_kspace(_wave(_N, 3), (_M, _M), apodization=1.5, return_to_source_grid=True)
