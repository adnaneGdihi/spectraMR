"""``SmartGeometricStandardization`` against ``data/transforms/geometric.py``: square images
resized bitwise (bilinear on both of torch's kernels, ``Ho + Wo`` either side of 128; nearest
for a ``LabelMap``), the others centre padded and cropped bitwise, the affine kept; refusals."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.geometric")

needs_fma = pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() == "DEFAULT", reason="torch's unfused DEFAULT kernel"
)


def _entries(h, w, dtype=torch.float32, label=False):
    g = torch.Generator().manual_seed(h * 31 + w)
    x = torch.randn(2, h, w, 3, generator=g, dtype=torch.float64) * 40
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(2, h, w, 3, generator=g, dtype=torch.float64))
    x = x.to(dtype)
    return {
        "input": ("scalar", x),
        "mri": ("label" if label else "scalar", x[:1] * 2),
        "other": ("scalar", x.clone()),
    }


def _both(target, e):
    want = owner.SmartGeometricStandardization(target)(build(owner_tio, e))
    got = P.SmartGeometricStandardization(target)(build(T, e))
    return want, got


@needs_fma
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("hw, target", [(19, (11, 27)), (24, (70, 66)), (13, (9, 140))])
def test_square_images_resize_bitwise(hw, target, dtype):
    assert_same(*_both(target, _entries(hw, hw, dtype)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.uint8])
@pytest.mark.parametrize("target", [(6, 13), (80, 90), (5, 5)])
def test_a_label_map_resizes_nearest_bitwise(target, dtype):
    e = _entries(10, 10)
    e["mri"] = ("label", (e["mri"][1].abs() % 7).to(dtype))
    e.pop("input")
    assert_same(*_both(target, e))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.complex64])
@pytest.mark.parametrize("hw, target", [((10, 6), (8, 8)), ((5, 9), (7, 4)), ((12, 7), (4, 3))])
def test_non_square_images_pad_and_crop_bitwise(hw, target, dtype):
    e = _entries(*hw)
    e = {
        k: (
            v[0],
            v[1].to(dtype)
            if dtype.is_complex or dtype.is_floating_point
            else v[1].round().to(dtype),
        )
        for k, v in e.items()
    }
    assert_same(*_both(target, e))


def test_an_image_at_the_target_is_untouched():
    want, got = _both((7, 7), _entries(7, 7))
    assert_same(want, got)
    assert torch.equal(got["input"].data, _entries(7, 7)["input"][1])


def test_refusals_name_the_dtype_and_sizes():
    with pytest.raises(TypeError, match=r"SmartGeometricStandardization.*torch\.int16"):
        P.SmartGeometricStandardization((5, 5))(
            build(T, {"input": ("scalar", torch.ones(1, 4, 4, 1, dtype=torch.int16))})
        )
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(RuntimeError, match="sizes should be greater than 0"):
            mod.SmartGeometricStandardization((0, 5))(build(tio, _entries(4, 4)))
    with pytest.raises(ValueError, match=r"target_shape\[:2\]"):
        P.SmartGeometricStandardization((5,))(build(T, _entries(4, 4)))
