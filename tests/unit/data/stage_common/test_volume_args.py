"""The volume transforms' argument checks keep torchio's messages."""

from __future__ import annotations

import pytest

from spectramr.data.stage_common import volume_args as va


def test_target_shape_refuses_a_string() -> None:
    with pytest.raises(TypeError, match="got string"):
        va._parse_target_shape("64", "voxels")


def test_target_shape_in_voxels_is_integral() -> None:
    assert va._parse_target_shape((64, None, 32.0), "voxels") == (64, None, 32)


def test_center_and_spacing_checks() -> None:
    with pytest.raises(ValueError, match='Center argument must be "image" or "origin"'):
        va._parse_center("corner")
    assert va._parse_spacing(2) == (2.0, 2.0, 2.0)
    with pytest.raises(ValueError, match="Spacing must be strictly positive"):
        va._parse_spacing((1, 0, 1))
