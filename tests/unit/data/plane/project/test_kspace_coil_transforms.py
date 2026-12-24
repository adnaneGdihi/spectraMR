"""``CoilCombineTransform`` against ``data/transforms/kspace_coil_transforms.py``: each method's
combined images (FFT and coil sums at float32 rounding), new ``ScalarImage`` objects, the real
even-channel pairing the owner applies, refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, kspace_entries, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.kspace_coil_transforms")

ATOL = dict.fromkeys(("input", "target", "kspace"), 2e-5)


def _entries(drop=(), **extra):
    e = {k: v for k, v in kspace_entries().items() if k not in drop}
    return {**e, **extra}


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "rss"},
        {"method": "rss_image"},
        {"method": "rss_image", "channel_groups": 2},
        {"method": "rss_per_channel"},
        {"method": "sense"},
        {"method": "sense", "keys": ["input"]},
        {"method": "rss", "keys": ["kspace", "sensitivity_complex"]},
    ],
)
def test_each_method_writes_what_the_owner_writes(kw):
    entries = _entries()
    want = owner.CoilCombineTransform(**kw)(build(owner_tio, entries))
    got = P.CoilCombineTransform(**kw)(build(T, entries))
    assert_same(want, got, atol={**ATOL, "sensitivity_complex": 2e-5})


def test_sense_reads_interleaved_real_maps_as_the_owner():
    maps = kspace_entries()["sensitivity_complex"][1]
    real = torch.stack([maps.real, maps.imag], 1).flatten(0, 1)
    entries = _entries(sensitivity_complex=("scalar", real))
    want = owner.CoilCombineTransform(method="sense")(build(owner_tio, entries))
    got = P.CoilCombineTransform(method="sense")(build(T, entries))
    assert_same(want, got, atol=ATOL)


def test_real_inputs_of_one_or_two_channels_pass_through():
    entries = _entries(
        kspace=("scalar", torch.randn(2, 8, 6, 1)), input=("scalar", torch.randn(1, 8, 6, 1))
    )
    want = owner.CoilCombineTransform()(build(owner_tio, entries))
    got = P.CoilCombineTransform()(build(T, entries))
    assert_same(want, got, atol=ATOL)


@pytest.mark.parametrize(
    "kw, entries",
    [
        ({}, _entries(kspace=("scalar", torch.randn(3, 8, 6, 1)))),
        ({"method": "sense"}, _entries(drop=("sensitivity_complex",))),
        ({"method": "sense"}, _entries(sensitivity_complex=("scalar", torch.rand(4, 8, 6, 1)))),
        ({"method": "rss_image", "channel_groups": 3}, _entries()),
    ],
)
def test_apply_time_refusals_are_the_owners(kw, entries):
    with pytest.raises(ValueError) as want:
        owner.CoilCombineTransform(**kw)(build(owner_tio, entries))
    with pytest.raises(ValueError) as got:
        P.CoilCombineTransform(**kw)(build(T, entries))
    assert str(got.value) == str(want.value)


def test_block_layout_maps_are_refused_as_the_owner():
    errors = []
    for tio, cls in ((owner_tio, owner), (T, P)):
        s = build(tio, _entries())
        s["sensitivity_complex"]["complex_layout"] = "block"
        with pytest.raises(ValueError) as e:
            cls.CoilCombineTransform(method="sense")(s)
        errors.append(str(e.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("kw", [{"channel_groups": 0}, {"channel_groups": 2, "method": "rss"}])
def test_construction_errors_are_the_owners(kw):
    with pytest.raises(ValueError) as want:
        owner.CoilCombineTransform(**kw)
    with pytest.raises(ValueError) as got:
        P.CoilCombineTransform(**kw)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("slices", [2, 3, 4])
def test_rss_pairs_slices_as_the_owner(slices):
    g = torch.Generator().manual_seed(slices)
    k = torch.complex(
        torch.randn(4, 8, 6, slices, generator=g), torch.randn(4, 8, 6, slices, generator=g)
    )
    entries = {"kspace": ("scalar", k)}
    want = owner.CoilCombineTransform(keys=["kspace"])(build(owner_tio, entries))
    got = P.CoilCombineTransform(keys=["kspace"])(build(T, entries))
    assert want["kspace"].data.shape[-1] == (slices // 2 if slices % 2 == 0 else slices)
    assert_same(want, got, atol={"kspace": 2e-5})


def test_rss_zero_imag_keeps_every_slice():
    k = torch.complex(torch.randn(4, 8, 6, 2), torch.randn(4, 8, 6, 2))
    t = P.CoilCombineTransform(keys=["kspace"])
    t._rss_volume_pairing = "zero_imag"
    got = t(build(T, {"kspace": ("scalar", k)}))["kspace"].data
    assert got.shape == (2, 8, 6, 2)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("keys", [None, ["target", "sensitivity_complex"]])
def test_complex_to_real_is_bitwise_the_owners(dtype, interleave, keys):
    e = _entries()
    for k in ("input", "target", "sensitivity_complex"):
        e[k] = (e[k][0], e[k][1].to(dtype))
    s_owner, s_plane = build(owner_tio, e), build(T, e)
    want = owner.ComplexToRealTransform(keys=keys, interleave=interleave)(s_owner)
    got = P.ComplexToRealTransform(keys=keys, interleave=interleave)(s_plane)
    assert_same(want, got)
    for k, image in want.get_images_dict(intensity_only=False).items():
        assert image.get("complex_layout") == got[k].get("complex_layout"), k


def test_complex_to_real_keeps_float64_when_asked():
    e = _entries()
    e["input"] = ("scalar", e["input"][1].to(torch.complex128))
    t = P.ComplexToRealTransform()
    t._interleaved_dtype = "source"
    got = t(build(T, e))["input"].data
    want = torch.view_as_real(e["input"][1]).permute(0, 4, 1, 2, 3).flatten(0, 1)
    assert got.dtype == torch.float64 and torch.equal(got, want)
