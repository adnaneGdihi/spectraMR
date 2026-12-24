"""``ScoutAcquisitionTransform`` against ``data/transforms/scout_acquisition.py``: the k-space
window bitwise in any dtype, the image-domain scout to FFT rounding (real and complex, float64),
one and several keys, a label map, absent keys, refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.scout_acquisition")

SHAPE = (12, 10, 2)


def _entries(dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    return {
        "input": ("scalar", torch.randn(2, *SHAPE, generator=g, dtype=dtype)),
        "target": ("scalar", torch.randn(1, *SHAPE, generator=g, dtype=dtype)),
        "mask": ("label", (torch.rand(1, *SHAPE, generator=g) > 0.5).float()),
        "name": "s0",
    }


def _run(entries, **kw):
    want = owner.ScoutAcquisitionTransform(**kw)(build(owner_tio, entries))
    got = P.ScoutAcquisitionTransform(**kw)(build(T, entries))
    return want, got


@pytest.mark.parametrize("res", [(4, 6), (5, 3), (12, 10)])
@pytest.mark.parametrize("keys", [("input",), ("input", "mask", "absent")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_the_kspace_scout_is_the_owners_bitwise(res, keys, dtype):
    assert_same(*_run(_entries(dtype), scout_resolution=res, keys=keys))


@pytest.mark.parametrize("res", [(4, 6), (5, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_the_image_scout_is_the_owners(res, dtype):
    double = dtype in (torch.float64, torch.complex128)
    tol = 1e-12 if double else 2e-6
    want, got = _run(
        _entries(dtype), scout_resolution=res, domain="image", keys=("input", "target")
    )
    assert_same(want, got, atol={"scout_input": tol, "scout_target": tol})


def test_refusals_are_the_owners():
    for kw in ({"domain": "fourier"}, {"scout_resolution": (0, 4)}, {"scout_resolution": [4, -1]}):
        with pytest.raises(ValueError) as w:
            owner.ScoutAcquisitionTransform(**kw)
        with pytest.raises(ValueError) as g:
            P.ScoutAcquisitionTransform(**kw)
        assert str(w.value) == str(g.value)
    with pytest.raises(ValueError) as w:
        _run(_entries(), scout_resolution=(13, 4))
    with pytest.raises(ValueError) as w2:
        P.ScoutAcquisitionTransform(scout_resolution=(13, 4))(build(T, _entries()))
    assert str(w2.value) == "scout_resolution (13, 4) larger than input spatial dims (12, 10)"
    del w
