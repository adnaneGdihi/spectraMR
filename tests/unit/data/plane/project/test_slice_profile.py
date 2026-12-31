"""``SliceProfileTransform`` against ``data/transforms/slice_profile.py``: the blur to the rounding
of torch's float32 ``conv1d`` (oneDNN's own summation order; the bound is the float32 rounding of
a ``K``-term sum, ``K eps32 max|x|``), decimation, stamps, refusals and their messages."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.slice_profile")


#: The recorded taps of this profile sum to this; the library's now sum to 1.
_GAIN = {"shinnar_le_roux": 0.7176}


def _recorded_gain(served, profile):
    """``served`` with the gain the kernel had when the outcomes were recorded."""
    if profile in _GAIN:
        for key in {"input", "target"} & set(served.keys()):
            served[key].set_data(served[key].data * _GAIN[profile])
    return served


def _entries(dtype=torch.float32, z=11):
    g = torch.Generator().manual_seed(z)
    x = (torch.randn(2, 6, 5, z, generator=g, dtype=torch.float64) * 30).to(dtype)
    return {"input": ("scalar", x), "target": ("scalar", x * 2), "other": ("scalar", x.clone())}


def _tol(e, k):
    return {key: k * 2.0**-23 * float(v[1].abs().max()) * 2 for key, v in e.items()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("profile, k", [("sinc_gauss", 21), ("gauss", 7), ("shinnar_le_roux", 33)])
@pytest.mark.parametrize("decimate, thickness", [(True, 4.0), (True, 7.0), (False, 5.0)])
def test_the_blur_is_the_owners_to_float32_rounding(profile, k, decimate, thickness, dtype):
    e = _entries(dtype)
    kw = {
        "profile": profile,
        "slice_thickness_mm": thickness,
        "kernel_length": k,
        "decimate": decimate,
    }
    want = owner.SliceProfileTransform(**kw)(build(owner_tio, e))
    got = P.SliceProfileTransform(**kw)(build(T, e))
    assert_same(want, _recorded_gain(got, profile), atol=_tol(e, k))


@pytest.mark.parametrize("profile, k", [("sinc_gauss", 21), ("gauss", 7), ("shinnar_le_roux", 33)])
@pytest.mark.parametrize("thickness", [2.6, 4.0, 7.3, 12.0])
def test_the_taps_are_the_owners(profile, k, thickness):
    # A unit delta at the centre of a length-K axis: each output is one product `tap * 1`.
    x = torch.zeros(1, 1, 1, k)
    x[..., k // 2] = 1.0
    e = {"input": ("scalar", x)}
    kw = {
        "profile": profile,
        "slice_thickness_mm": thickness,
        "kernel_length": k,
        "decimate": False,
    }
    want = owner.SliceProfileTransform(**kw)(build(owner_tio, e))
    atol = {"input": 1e-7} if profile in _GAIN else None
    got = P.SliceProfileTransform(**kw)(build(T, e))
    assert_same(want, _recorded_gain(got, profile), atol=atol)


@pytest.mark.parametrize("z_axis, thickness", [(1, 3.0), (2, 2.4), (0, 9.0)])
def test_other_axes_and_their_spacing(z_axis, thickness):
    e = _entries(z=4)
    kw = {
        "slice_thickness_mm": thickness,
        "z_axis": z_axis,
        "kernel_length": 5,
        "keys": ("target",),
    }
    want = owner.SliceProfileTransform(**kw)(build(owner_tio, e))
    assert_same(want, P.SliceProfileTransform(**kw)(build(T, e)), atol=_tol(e, 5))


@pytest.mark.parametrize(
    "kw",
    [{"slice_thickness_mm": 1}, {"z_axis": 4}, {"z_axis": -1}],
)
def test_apply_time_refusals_are_the_owners(kw):
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(Exception) as e:
            mod.SliceProfileTransform(**kw)(build(tio, _entries()))
        raised.append((type(e.value), str(e.value)))
    assert raised[0] == raised[1]


@pytest.mark.parametrize(
    "kw",
    [{"profile": "box"}, {"slice_thickness_mm": 0}, {"kernel_length": 2}, {"kernel_length": 8}],
)
def test_constructor_checks_are_the_owners(kw):
    msgs = []
    for mod in (owner, P):
        with pytest.raises(ValueError) as e:
            mod.SliceProfileTransform(**kw)
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1]


def test_complex_and_integer_images_are_refused_by_name():
    for dtype in (torch.complex64, torch.int16):
        e = {"input": ("scalar", torch.ones(1, 3, 3, 5, dtype=dtype))}
        with pytest.raises(TypeError, match="SliceProfileTransform on the plane"):
            P.SliceProfileTransform()(build(T, e))


def _subject(z_spacings, shape=(1, 4, 4, 16), **kw):
    return T.Subject(
        {
            k: T.ScalarImage(tensor=torch.rand(*shape), affine=np.diag([1.0, 1.0, z, 1.0]))
            for k, z in z_spacings.items()
        },
        **kw,
    )


def _impulse(**kw):
    vol = torch.zeros(1, 8, 8, 16)
    vol[0, 4, 4, 8] = 1.0
    s = T.Subject(input=T.ScalarImage(tensor=vol))
    return P.SliceProfileTransform(decimate=False, keys=("input",), **kw)(s)["input"].data


def test_the_profile_acts_on_z_only_and_keeps_the_energy():
    out = _impulse(profile="gauss", slice_thickness_mm=4.0)
    assert out[0, 4, 4, 7] > 0 and out[0, 3, 4, 8] == 0 and out[0, 4, 3, 8] == 0
    assert float(out[0, 4, 4, 7]) == pytest.approx(0.19749236106872559, rel=1e-6)
    assert float(out[0, 4, 4, 7]) == pytest.approx(float(out[0, 4, 4, 9]), rel=1e-5)
    assert float(out.sum()) == pytest.approx(1.0, rel=1e-4)


def test_the_decimation_stamp_survives_patching_and_a_blur_adds_none():
    s = T.Subject(input=T.ScalarImage(tensor=torch.rand(1, 8, 8, 16)))
    out = P.SliceProfileTransform(profile="gauss", slice_thickness_mm=4.0, keys=("input",))(s)
    with T.draw_scope("s", pass_index=0, seed=1):
        patch = next(iter(T.UniformSampler((4, 4, 8))(out)))
    assert (patch["slice_profile_ratio"], patch["slice_profile_z_axis"]) == (4, 3)
    blur = P.SliceProfileTransform(slice_thickness_mm=4.0, decimate=False, keys=("input",))(
        T.Subject(input=T.ScalarImage(tensor=torch.rand(1, 4, 4, 8)))
    )
    assert "slice_profile_ratio" not in blur


def test_keys_decimated_by_different_ratios_raise():
    with pytest.raises(ValueError, match="different ratios"):
        P.SliceProfileTransform(slice_thickness_mm=4.0)(_subject({"input": 1.0, "target": 2.0}))


def test_a_thickness_thinner_than_the_slice_spacing_raises_and_a_missing_key_is_skipped():
    with pytest.raises(ValueError, match=r"slice_thickness_mm=1\.0 is thinner than the 2\.0 mm"):
        P.SliceProfileTransform(slice_thickness_mm=1.0, keys=("input",))(
            _subject({"input": 2.0}, shape=(1, 8, 8, 8))
        )
    out = P.SliceProfileTransform(keys=("input", "target"))(_subject({"input": 1.0}, shape=(1, 4, 4, 8)))
    assert "input" in out and "target" not in out
