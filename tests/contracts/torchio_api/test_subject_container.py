"""Subject / Image container: what call sites read off a sample."""

import copy

import pytest
import torch

from tests.contracts.torchio_api._helpers import ramp


def make(tio):
    t = ramp()
    return t, tio.Subject(
        t1=tio.ScalarImage(tensor=t), seg=tio.LabelMap(tensor=(t > 100).float()), age=3
    )


def test_geometry_properties(tio):
    _, s = make(tio)
    assert s.shape == (1, 5, 6, 7)
    assert tuple(s.spatial_shape) == (5, 6, 7)
    assert tuple(s.spacing) == (1.0, 1.0, 1.0)


def test_image_data_and_affine(tio):
    t, s = make(tio)
    assert torch.equal(s["t1"].data, t) and s["t1"].data.dtype == torch.float32
    assert tuple(s["t1"].affine.shape) == (4, 4)
    assert torch.equal(torch.as_tensor(s["t1"].affine), torch.eye(4, dtype=torch.float64))


def test_dict_like_access_keeps_insertion_order_and_plain_attributes(tio):
    _, s = make(tio)
    assert list(s.keys()) == ["t1", "seg", "age"]
    assert s["age"] == 3 and "age" in s and "missing" not in s


def test_image_classes_and_first_image(tio):
    _, s = make(tio)
    assert isinstance(s["t1"], tio.ScalarImage) and isinstance(s["seg"], tio.LabelMap)
    assert s.get_first_image() is s["t1"]


def test_subject_copy_is_shallow_and_shares_images(tio):
    # The hazard behind "in-place edits only on buffers the loader owns": a copy() aliases data.
    _, s = make(tio)
    c = s.copy()
    assert c["t1"] is s["t1"]
    c["t1"].data.add_(1)
    assert s["t1"].data[0, 0, 0, 0] == 1


def test_deepcopy_isolates_the_data(tio):
    _, s = make(tio)
    d = copy.deepcopy(s)
    d["t1"].data.add_(1)
    assert d["t1"] is not s["t1"] and s["t1"].data[0, 0, 0, 0] == 0


def test_add_image_registers_a_named_image(tio):
    _, s = make(tio)
    s.add_image(tio.ScalarImage(tensor=torch.zeros(1, 5, 6, 7)), "extra")
    assert "extra" in s and tuple(s["extra"].data.shape) == (1, 5, 6, 7)


def test_constants_used_as_dict_keys(tio):
    assert tio.DATA == "data" and tio.LOCATION == "location"


def test_dataset_applies_its_transform_on_access_and_reports_length(tio):
    ds = tio.SubjectsDataset([make(tio)[1] for _ in range(3)], transform=tio.Crop(1))
    assert len(ds) == 3 and tuple(ds[0].spatial_shape) == (3, 4, 5)


@pytest.mark.parametrize("bad", [torch.zeros(5, 6, 7), torch.zeros(1, 5, 6)])
def test_image_tensor_must_be_4d(tio, bad):
    with pytest.raises((ValueError, RuntimeError)):
        tio.ScalarImage(tensor=bad)
