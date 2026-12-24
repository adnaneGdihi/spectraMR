"""The acquired-extent stamp survives padding and patching, and moved padding is refused."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.acquired_extent import ACQUIRED_EXTENT_KEY, acquired_region
import spectramr.data.plane as tio
from spectramr.data.collation.strategies import ImageCollateStrategy
from spectramr.data.plane.project.acquired_extent import RefuseSpatialAugmentationOfPaddedSlice, StampAcquiredExtent
from spectramr.data.plane.project.minimum_spatial_size import _EnsureMinimumSpatialSize

pytestmark = pytest.mark.usefixtures("plane_draws")


def _subject(w: int, h: int, d: int = 3) -> tio.Subject:
    return tio.Subject(target=tio.ScalarImage(tensor=torch.rand(1, w, h, d)))


def _stamped(w: int, h: int, patch: tuple[int, int, int]) -> tio.Subject:
    return tio.Compose([StampAcquiredExtent(), _EnsureMinimumSpatialSize(patch)])(_subject(w, h))


def test_the_stamp_records_the_grid_and_padding_moves_it() -> None:
    assert _stamped(12, 10, (8, 8, 1))[ACQUIRED_EXTENT_KEY].tolist() == [0, 0, 0, 12, 10, 3]
    padded = _stamped(12, 10, (16, 13, 1))
    assert padded["target"].spatial_shape == (16, 13, 3)
    assert padded[ACQUIRED_EXTENT_KEY].tolist() == [2, 1, 0, 12, 10, 3]


def test_a_patch_carries_the_stamp_and_its_location_into_the_batch() -> None:
    sampler = tio.data.UniformSampler(patch_size=(8, 10, 1))
    patches = list(sampler(_stamped(12, 10, (8, 10, 1)), num_patches=2))
    batch = ImageCollateStrategy(squeeze_depth_dim=True).collate(patches)
    assert batch["target"].shape[-2:] == (8, 10)
    regions = acquired_region(batch, tuple(batch["target"].shape[-2:]))
    assert all(r.size == (12, 10) and not r.is_inside_input for r in regions)


def test_a_whole_slice_patch_on_depth_is_whole() -> None:
    sampler = tio.data.UniformSampler(patch_size=(12, 10, 1))
    patches = list(sampler(_stamped(12, 10, (12, 10, 1)), 2))
    batch = ImageCollateStrategy(squeeze_depth_dim=True).collate(patches)
    assert all(r.is_whole_input for r in acquired_region(batch, tuple(batch["target"].shape[-2:])))


def test_a_spatial_augmentation_of_a_padded_slice_is_refused_and_of_a_whole_one_is_not() -> None:
    guard = RefuseSpatialAugmentationOfPaddedSlice()
    guard(_stamped(12, 10, (12, 10, 1)))
    with pytest.raises(ValueError, match="zero-padded slice"):
        guard(_stamped(12, 10, (16, 13, 1)))
