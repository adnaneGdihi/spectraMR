"""``NoiseGateTransform`` against ``data/transforms/ulf_noise_gate.py``: the gate bitwise in
float32 and float64 (signed zeros, NaN and ties included), integer images lifted to float32,
a fill value, an absent target,
refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.ulf_noise_gate")


def _entries(dtype=torch.float32, seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 8, 6, 2, generator=g).to(dtype)
    if special:
        x[0, 0, 0, 0] = float("nan")
        x[0, 1, :, 0] = 0.25  # ties at the floor
        x[1, 2, 3, 1] = -0.0
    return {
        "input": ("scalar", x),
        "target": ("scalar", x.abs() * 3),
        "mask": ("label", torch.ones(1, 8, 6, 2)),
    }


def _run(entries, **kw):
    want = owner.NoiseGateTransform(**kw)(build(owner_tio, entries))
    got = P.NoiseGateTransform(**kw)(build(T, entries))
    assert_same(want, got)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("special", [False, True])
@pytest.mark.parametrize("p", [5.0, 0.0, 50.0, 99.9, 100.0])
def test_the_gate_is_bitwise_the_owners(dtype, special, p):
    _run(_entries(dtype, special=special), keys=("input", "target"), threshold_percentile=p)


@pytest.mark.parametrize("value", [-1.0, 0.5])
def test_a_fill_value_is_the_owners(value):
    _run(_entries(special=True), keys=("input",), threshold_percentile=30.0, mask_value=value)


@pytest.mark.parametrize("dtype", [torch.int16, torch.uint8, torch.int64])
def test_integer_images_are_lifted_to_float32_as_the_owner(dtype):
    x = torch.randint(0, 50, (1, 8, 6, 2), generator=torch.Generator().manual_seed(3)).to(dtype)
    _run({"input": ("scalar", x)}, keys=("input",), threshold_percentile=40.0)


def test_an_absent_target_is_skipped():
    entries = _entries()
    del entries["target"]
    _run(entries, keys=("input", "target"))


def test_errors_are_the_owners():
    with pytest.raises(ValueError) as want:
        owner.NoiseGateTransform(keys=())
    with pytest.raises(ValueError) as got:
        P.NoiseGateTransform(keys=())
    assert str(got.value) == str(want.value)
    for entries, keys in (
        (_entries(), ("absent",)),
        ({"input": ("scalar", torch.randn(1, 4, 4, 1, dtype=torch.complex64))}, ("input",)),
        ({"input": ("scalar", torch.randn(1, 4, 4, 1).half())}, ("input",)),
    ):
        with pytest.raises((KeyError, TypeError)) as want:
            owner.NoiseGateTransform(keys=keys)(build(owner_tio, entries))
        with pytest.raises(want.type) as got:
            P.NoiseGateTransform(keys=keys)(build(T, entries))
        assert str(got.value) == str(want.value)


def test_a_misspelt_option_is_refused_by_name():
    from spectramr.data.plane._native import native

    good = {"keys": ["input"], "threshold_percentile": 20.0, "mask_value": 0.0}
    native.plane_project_check("NoiseGateTransform", good)
    with pytest.raises(ValueError, match='NoiseGateTransform has no option "mask_valu"'):
        native.plane_project_check("NoiseGateTransform", {**good, "mask_valu": 0.0})
