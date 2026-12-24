"""Where the acquisition sits in a twin input, from the stamp and the patch location."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.acquired_extent import (
    ACQUIRED_EXTENT_KEY,
    PATCH_LOCATION_KEY,
    AcquiredRegion,
    acquired_region,
    extent_stamp,
)


def _batch(stamps, locations=None):
    batch = {ACQUIRED_EXTENT_KEY: torch.stack([extent_stamp(o, n) for o, n in stamps])}
    if locations is not None:
        batch[PATCH_LOCATION_KEY] = torch.tensor(locations, dtype=torch.int64)
    return batch


def test_a_whole_slice_is_the_whole_input() -> None:
    regions = acquired_region(_batch([((0, 0, 0), (16, 12, 4))] * 2), (16, 12))
    assert regions == (AcquiredRegion((0, 0), (16, 12), (16, 12)),) * 2
    assert regions[0].is_whole_input


def test_a_patch_of_the_whole_slice_on_depth_is_still_whole() -> None:
    loc = [[0, 0, 2, 16, 12, 3]]
    assert acquired_region(_batch([((0, 0, 0), (16, 12, 4))], loc), (16, 12))[0].is_whole_input


def test_an_in_plane_window_is_reported_outside_the_input() -> None:
    loc = [[4, 0, 0, 12, 12, 1]]
    (region,) = acquired_region(_batch([((0, 0, 0), (16, 12, 1))], loc), (8, 12))
    assert region.offset == (-4, 0) and not region.is_inside_input


def test_a_padded_slice_sits_inside_the_input() -> None:
    (region,) = acquired_region(_batch([((2, 1, 0), (12, 10, 1))]), (16, 12))
    assert region.is_inside_input and not region.is_whole_input


def test_each_sample_gets_its_own_region() -> None:
    regions = acquired_region(
        _batch([((0, 0, 0), (16, 12, 1)), ((2, 1, 0), (12, 10, 1))]), (16, 12)
    )
    assert [r.offset for r in regions] == [(0, 0), (2, 1)]


def test_a_loader_batch_without_a_stamp_is_refused_and_a_bare_call_is_not_checked() -> None:
    with pytest.raises(ValueError, match="no 'acquired_extent' stamp"):
        acquired_region({"target": torch.zeros(1)}, (16, 12))
    assert acquired_region(None, (16, 12)) is None
