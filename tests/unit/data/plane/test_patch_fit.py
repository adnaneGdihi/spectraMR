"""``narrow_to_patch_fit`` drops the index records smaller than the queue patch, from the record
shapes alone; each planted shape is one way a record fails to fit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.plane.patch_fit import narrow_to_patch_fit


def _cfg(patch, pads=False):
    return SimpleNamespace(patch_size=patch, pads_smaller_slices=pads)


def _rec(shape, path="a.h5"):
    return {"shape": list(shape), "primary_path": path}


def test_a_record_smaller_in_plane_is_dropped():
    index = [_rec((4, 2, 8, 8)), _rec((4, 2, 16, 16)), _rec((4, 2, 16, 8))]
    assert narrow_to_patch_fit(index, _cfg((16, 16, 1))) == [index[1]]


def test_a_nifti_record_shallower_than_a_3d_patch_is_dropped():
    deep, shallow = _rec((1, 16, 16, 8), "a.nii.gz"), _rec((1, 16, 16, 2), "b.nii.gz")
    assert narrow_to_patch_fit([deep, shallow], _cfg((16, 16, 4))) == [deep]


def test_padded_slices_constrain_only_the_depth():
    small, deep = _rec((8, 2, 4, 4)), _rec((1, 2, 4, 4))
    assert narrow_to_patch_fit([small, deep], _cfg((16, 16, 4), pads=True)) == [small]


def test_nothing_dropped_returns_the_same_list():
    index = [_rec((4, 2, 16, 16))]
    assert narrow_to_patch_fit(index, _cfg((16, 16, 1))) is index


def test_records_without_a_shape_are_left_for_the_queue_route_to_filter():
    index = [{"primary_path": "a.h5"}, _rec((4, 2, 4, 4))]
    assert narrow_to_patch_fit(index, _cfg((16, 16, 1))) is index


def test_no_record_fitting_raises_naming_the_patch():
    with pytest.raises(ValueError, match=r"All 2 train subject.*patch_size=\(16, 16, 1\)"):
        narrow_to_patch_fit([_rec((4, 2, 4, 4)), _rec((4, 2, 8, 8))], _cfg((16, 16, 1)))
