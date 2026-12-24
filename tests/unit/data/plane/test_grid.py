"""GridSampler and GridAggregator against torchio's: locations, patches and every output voxel bitwise."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import plane, subject
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")

GRIDS = [
    ((1, 24, 20, 16), (8, 8, 8), (4, 4, 4), None),
    ((1, 17, 19, 9), (5, 7, 3), (2, 4, 0), None),
    ((2, 16, 16, 16), (6, 6, 6), (2, 2, 2), "reflect"),
    ((1, 12, 10, 8), (4, 4, 4), (0, 0, 0), 0.5),
]


def _pair(shape, patch, overlap, padding):
    owner = volumes.GridSampler(subject(volumes, shape), patch, overlap, padding)
    mine = plane.GridSampler(subject(plane, shape), patch, overlap, padding)
    return owner, mine


@pytest.mark.parametrize(("shape", "patch", "overlap", "padding"), GRIDS)
def test_locations_and_patches_are_the_owners(shape, patch, overlap, padding):
    owner, mine = _pair(shape, patch, overlap, padding)
    assert np.array_equal(mine.locations, owner.locations) and len(mine) == len(owner)
    for i in (0, len(owner) // 2, len(owner) - 1):
        a, b = owner[i], mine[i]
        assert torch.equal(b[plane.LOCATION], a[volumes.LOCATION])
        for key in ("image", "label"):
            assert torch.equal(b[key].data, a[key].data)
            assert np.array_equal(b[key].affine, a[key].affine)


def _aggregate(tio, sampler, mode, factor=1, dtype=torch.float32, batch=5):
    agg = tio.GridAggregator(sampler, overlap_mode=mode, downsampling_factor=factor)
    for start in range(0, len(sampler), batch):
        patches = [sampler[i] for i in range(start, min(start + batch, len(sampler)))]
        data = torch.stack([p["image"].data for p in patches]).to(dtype)
        if factor > 1:
            data = data[..., ::factor, ::factor, ::factor].contiguous()
        agg.add_batch(data, torch.stack([p[tio.LOCATION] for p in patches]))
    return agg.get_output_tensor()


@pytest.mark.parametrize("mode", ["crop", "average", "hann"])
@pytest.mark.parametrize(("shape", "patch", "overlap", "padding"), GRIDS)
def test_aggregator_output_is_the_owners(mode, shape, patch, overlap, padding):
    owner, mine = _pair(shape, patch, overlap, padding)
    want, got = _aggregate(volumes, owner, mode), _aggregate(plane, mine, mode)
    assert got.dtype == want.dtype and torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_crop_mode_keeps_any_dtype_and_average_takes_float64(dtype):
    owner, mine = _pair((1, 12, 10, 8), (4, 4, 4), (2, 2, 2), None)
    with pytest.warns(RuntimeWarning) if dtype == torch.int64 else contextlib.nullcontext():
        got = _aggregate(plane, mine, "crop", dtype=dtype)
    want = _aggregate(volumes, owner, "crop", dtype=dtype)
    assert torch.equal(got, want)
    if dtype == torch.float64:
        assert torch.equal(
            _aggregate(plane, mine, "average", dtype=dtype),
            _aggregate(volumes, owner, "average", dtype=dtype),
        )


def test_downsampled_crop_mode_is_the_owners():
    owner, mine = _pair((1, 16, 16, 16), (8, 8, 8), (4, 4, 4), None)
    want, got = _aggregate(volumes, owner, "crop", 2), _aggregate(plane, mine, "crop", 2)
    assert torch.equal(got, want)


def test_unsupported_inputs_raise():
    _, mine = _pair((1, 12, 10, 8), (4, 4, 4), (2, 2, 2), None)
    with pytest.raises(ValueError, match="even"):
        plane.GridSampler(subject(plane), 4, (1, 1, 1))
    with pytest.raises(ValueError, match="Overlap mode"):
        plane.GridAggregator(mine, overlap_mode="max")
    with pytest.raises(TypeError, match="float32"):
        _aggregate(plane, mine, "hann", dtype=torch.float64)
    with pytest.raises(TypeError, match="int64"):
        _aggregate(plane, mine, "average", dtype=torch.int64)
