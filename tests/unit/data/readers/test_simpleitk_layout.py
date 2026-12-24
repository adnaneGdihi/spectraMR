"""The MetaImage, NRRD and GIPL adapters against ``GetArrayFromImage`` for every basic index."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.readers import read
from tests.utils.sitk_oracle import require_sitk

sitk = require_sitk()

pytestmark = pytest.mark.differential

SHAPES = {"2d": (5, 6), "3d": (4, 5, 6), "one_plane": (1, 5, 6), "4d": (3, 4, 5, 6)}
INDICES = {
    "all": (),
    "last": (-1,),
    "numpy_int": (np.int64(0),),
    "planes": (slice(0, 3),),
    "stepped": (slice(None, None, 2),),
    "reversed": (slice(None, None, -1),),
    "plane_window": (0, slice(1, 4)),
    "trailing": (Ellipsis, 1),
    "both_ends": (slice(0, 2), Ellipsis, slice(2, 5)),
    "two_ints": (0, 1),
}


def _write(path, shape, *, vector=False) -> np.ndarray:
    """A volume of ``shape`` written by SimpleITK, as SimpleITK reads it back."""
    data = np.random.default_rng(0).integers(-500, 500, shape).astype(np.int16)
    sitk.WriteImage(sitk.GetImageFromArray(data, isVector=vector), str(path))
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


@pytest.mark.parametrize("ext", ["mha", "nrrd", "gipl"])
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_every_basic_index_equals_simpleitk(tmp_path, ext, shape) -> None:
    path = tmp_path / f"v.{ext}"
    whole = _write(path, shape)
    for name, index in INDICES.items():
        want = torch.from_numpy(np.array(whole[index]))
        got = read(path, index)
        assert got.array.dtype == want.dtype and torch.equal(got.array, want), name
        assert got.attrs["shape_on_disk"] == whole.shape, name
        out = torch.zeros_like(want)
        assert read(path, index, out=out).array is out and torch.equal(out, want), name


@pytest.mark.parametrize("ext", ["mha", "nrrd", "gipl"])
def test_an_index_the_volume_does_not_have_raises(tmp_path, ext) -> None:
    path = tmp_path / f"v.{ext}"
    _write(path, (4, 5, 6))
    for index in ((4,), (0, 0, 0, 0)):
        with pytest.raises(IndexError):
            read(path, index)
    for index in ((None,), ([0, 1],), (True,), (Ellipsis, 0, Ellipsis)):
        with pytest.raises((ValueError, IndexError)):
            read(path, index)


def test_a_vector_nrrd_keeps_its_components_last(tmp_path) -> None:
    whole = _write(tmp_path / "v.nrrd", (4, 5, 6, 3), vector=True)
    record = read(tmp_path / "v.nrrd", (slice(1, 3),))
    assert torch.equal(record.array, torch.from_numpy(whole[1:3].copy()))
    assert record.attrs["axis_order"] == "zyx?"


@pytest.mark.parametrize("ext", ["mha", "nrrd"])
@pytest.mark.parametrize(
    ("shape", "order"), [((5, 6), "yx"), ((4, 5, 6), "zyx"), ((3, 4, 5, 6), "?zyx")]
)
def test_axis_order_names_each_axis_once(tmp_path, ext, shape, order) -> None:
    _write(tmp_path / f"v.{ext}", shape)
    assert read(tmp_path / f"v.{ext}").attrs["axis_order"] == order
