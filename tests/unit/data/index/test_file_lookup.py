"""``header_depth``: the window depth of an on-disk NIfTI header shape."""

from __future__ import annotations

import pytest

from spectramr.data.index.file_lookup import header_depth


@pytest.mark.parametrize("canonical", [True, False])
def test_3d_depth_is_the_last_axis(canonical):
    assert header_depth((8, 8, 5), -1, canonical) == 5


@pytest.mark.parametrize("canonical", [True, False])
def test_4d_depth_ignores_the_channel_axis(canonical):
    # Z=5 and C=3 differ, so a read of the raw last axis would return 3.
    assert header_depth((8, 8, 5, 3), -1, canonical) == 5


def test_a_2d_file_is_one_slice():
    assert header_depth((8, 6), -1, True) == 1


def test_a_transposed_volume_is_canonicalised():
    assert header_depth((3, 8, 8), -1, True) == 3
    assert header_depth((3, 8, 8), -1, False) == 8
