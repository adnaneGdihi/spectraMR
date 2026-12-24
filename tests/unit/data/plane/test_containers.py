"""``Image`` and ``Subject``: dict behaviour, memory ownership, copies and pickling."""

from __future__ import annotations

import copy
import io
import pickle
from collections.abc import Mapping
from multiprocessing.reduction import ForkingPickler

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import plane, subject


def test_isinstance_relations_and_dict_access():
    s = subject(plane)
    assert isinstance(s, dict) and isinstance(s, Mapping)
    assert isinstance(s["image"], plane.ScalarImage) and isinstance(s["image"], plane.Image)
    assert isinstance(s["label"], plane.LabelMap) and not isinstance(s["label"], plane.ScalarImage)
    assert s.image is s["image"]
    assert len(s) == 3
    assert sorted(s["image"]) == ["affine", "data", "path", "stem", "type"]


def test_set_data_adopts_the_callers_tensor_without_copying():
    t = torch.rand(1, 4, 5, 6)
    image = plane.ScalarImage(tensor=t)
    assert image.data is t
    t[0, 0, 0, 0] = 7.0
    assert image.data[0, 0, 0, 0] == 7.0


def test_a_native_output_owns_its_buffer_after_the_input_is_gone():
    s = subject(plane)
    out = plane.Crop((1, 1, 1, 1, 1, 1))(s)
    data = out["image"].data
    expected = data.clone()
    del s, out
    assert torch.equal(data, expected)
    assert data.numpy().base is not None


def test_a_transform_with_copy_leaves_the_input_and_shares_no_buffer():
    s = subject(plane)
    before = s["image"].data.clone()
    out = plane.Compose([plane.Flip(0), plane.ZNormalization()])(s)
    assert torch.equal(s["image"].data, before)
    for name in ("image", "label"):
        assert out[name].data.data_ptr() != s[name].data.data_ptr()
        assert not out[name]._plane_shared


def test_a_python_transform_after_a_native_one_never_writes_the_input():
    class InPlace(plane.IntensityTransform):
        def apply_transform(self, subject):
            for image in self.get_images(subject):
                image.data.mul_(0)
            return subject

    s = subject(plane)
    before = s["image"].data.clone()
    plane.Compose([plane.Crop(0), InPlace()])(s)
    assert torch.equal(s["image"].data, before)


def test_subject_copy_is_shallow_and_deepcopy_owns_its_data():
    s = subject(plane)
    shallow = s.copy()
    assert shallow["image"] is s["image"]
    deep = copy.deepcopy(s)
    assert deep["image"] is not s["image"]
    assert deep["image"].data.data_ptr() != s["image"].data.data_ptr()
    assert torch.equal(deep["image"].data, s["image"].data)
    assert np.array_equal(deep["image"].affine, s["image"].affine)


def test_pickle_round_trip_keeps_values_attributes_and_history():
    s = subject(plane)
    s["domain"] = "kspace"
    s = plane.Flip(1)(s)
    again = pickle.loads(pickle.dumps(s))
    assert type(again) is type(s) and type(again["label"]) is plane.LabelMap
    assert again.domain == "kspace"
    assert torch.equal(again["image"].data, s["image"].data)
    assert again.applied_transforms == s.applied_transforms


def test_forking_pickler_moves_the_tensor_to_shared_memory():
    s = subject(plane)
    buffer = io.BytesIO()
    ForkingPickler(buffer, pickle.HIGHEST_PROTOCOL).dump(s)
    again = pickle.loads(buffer.getvalue())
    assert torch.equal(again["image"].data, s["image"].data)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.int64, torch.bool])
def test_dtypes_round_trip_through_the_native_operations(dtype):
    data = (torch.randn(2, 5, 6, 7) * 4).to(dtype)
    image = plane.ScalarImage(tensor=data)
    s = plane.Subject(image=image)
    out = plane.Pad((1, 0, 0, 2, 3, 1))(plane.Flip((0, 2))(s))
    want = torch.nn.functional.pad(
        data.flip(1, 3).to(torch.uint8 if dtype == torch.bool else dtype), (3, 1, 0, 2, 1, 0)
    )
    assert out["image"].data.dtype == want.dtype
    assert torch.equal(out["image"].data, want)
    assert pickle.loads(pickle.dumps(out))["image"].data.dtype == want.dtype


def test_the_affine_is_validated_and_stored_as_float64():
    image = plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 2), affine=np.diag([2, 3, 4, 1]))
    assert image.affine.dtype == np.float64 and image.spacing == (2.0, 3.0, 4.0)
    with pytest.raises(ValueError):
        image.affine = np.eye(3)
    with pytest.raises(TypeError):
        image.affine = [[1]]
