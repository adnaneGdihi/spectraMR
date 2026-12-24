"""The provider's region verdict and the unpad/pad pair around a padded slice."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.acquired_extent import AcquiredRegion
from spectramr.infrastructure.physics.digital_twin.regions import checked_region, pad_to, unpad


def test_a_padded_region_round_trips_and_leaves_zeros_outside() -> None:
    region = AcquiredRegion((2, 1), (4, 3), (8, 6))
    x = torch.rand(1, 1, 8, 6)
    native = unpad(x, region)
    assert native.shape[-2:] == (4, 3)
    back = pad_to(native, region)
    assert torch.equal(back[..., 2:6, 1:4], x[..., 2:6, 1:4])
    inside = torch.zeros(8, 6, dtype=torch.bool)
    inside[2:6, 1:4] = True
    assert not back[..., ~inside].any()


def test_a_window_is_refused_and_none_is_unchecked() -> None:
    with pytest.raises(ValueError, match="crop or a window"):
        checked_region(AcquiredRegion((-1, 0), (8, 6), (6, 6)), (6, 6))
    assert checked_region(None, (6, 6)) is None
