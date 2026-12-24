"""``StampAcquiredExtent`` and ``RefuseSpatialAugmentationOfPaddedSlice`` on the plane: the
stamp records the grid and padding moves it, a patch carries the stamp and its location into the
batch, and a spatial augmentation of a padded slice is refused (the owner's cases, as literals)."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.core.acquired_extent import ACQUIRED_EXTENT_KEY, acquired_region
from spectramr.data.collation.strategies import ImageCollateStrategy
from tests.unit.data.plane.project._parity import plane as T


def _stamped(w: int, h: int, patch: tuple[int, int, int]):
    subject = T.Subject(target=T.ScalarImage(tensor=torch.rand(1, w, h, 3)))
    return T.Compose([P.StampAcquiredExtent(), P._EnsureMinimumSpatialSize(patch)])(subject)


def _patches(subject, size):
    with T.draw_scope("s", seed=1):
        return list(T.UniformSampler(patch_size=size)(subject, num_patches=2))


def test_the_stamp_records_the_grid_and_padding_moves_it() -> None:
    assert _stamped(12, 10, (8, 8, 1))[ACQUIRED_EXTENT_KEY].tolist() == [0, 0, 0, 12, 10, 3]
    padded = _stamped(12, 10, (16, 13, 1))
    assert padded["target"].spatial_shape == (16, 13, 3)
    assert padded[ACQUIRED_EXTENT_KEY].tolist() == [2, 1, 0, 12, 10, 3]


def _plane_size(batch) -> tuple[int, int]:
    height, width = batch["target"].shape[-2:]
    return height, width


def test_a_patch_carries_the_stamp_and_its_location_into_the_batch() -> None:
    patches = _patches(_stamped(12, 10, (8, 10, 1)), (8, 10, 1))
    batch = ImageCollateStrategy(squeeze_depth_dim=True).collate(patches)
    assert batch["target"].shape[-2:] == (8, 10)
    regions = acquired_region(batch, _plane_size(batch))
    assert regions is not None
    assert all(r.size == (12, 10) and not r.is_inside_input for r in regions)


def test_a_whole_slice_patch_on_depth_is_whole() -> None:
    patches = _patches(_stamped(12, 10, (12, 10, 1)), (12, 10, 1))
    batch = ImageCollateStrategy(squeeze_depth_dim=True).collate(patches)
    regions = acquired_region(batch, _plane_size(batch))
    assert regions is not None and all(r.is_whole_input for r in regions)


def test_a_spatial_augmentation_of_a_padded_slice_is_refused_and_of_a_whole_one_is_not() -> None:
    guard = P.RefuseSpatialAugmentationOfPaddedSlice()
    guard(_stamped(12, 10, (12, 10, 1)))
    with pytest.raises(ValueError, match="zero-padded slice"):
        guard(_stamped(12, 10, (16, 13, 1)))
