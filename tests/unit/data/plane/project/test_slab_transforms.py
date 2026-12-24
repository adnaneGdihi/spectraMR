"""``SlabToChannel`` and ``SelectMiddleSlice`` against ``data/transforms/slab_transforms.py``:
bitwise in every plane dtype, include lists, the owner's width test, refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.slab_transforms")

DTYPES = [torch.float32, torch.float64, torch.complex64, torch.int16, torch.uint8, torch.float16]


def _entries(dtype=torch.float32, shape=(2, 5, 4, 3)):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(*shape, generator=g) * 10).to(dtype)
    return {
        "input": ("scalar", x),
        "target": ("scalar", x.flip(0) if dtype != torch.uint8 else x + 1),
        "mask": ("label", (x.real if x.is_complex() else x).float().gt(0).float()[:1]),
        "name": "s",
    }


def _run(cls, entries, **kw):
    want = getattr(owner, cls)(**kw)(build(owner_tio, entries))
    got = getattr(P, cls)(**kw)(build(T, entries))
    assert_same(want, got)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cls", ["SlabToChannel", "SelectMiddleSlice"])
def test_bitwise_the_owners_in_every_dtype(cls, dtype):
    _run(cls, _entries(dtype))


@pytest.mark.parametrize("shape", [(1, 1, 4, 3), (3, 6, 2, 1), (2, 4, 4, 4)])
@pytest.mark.parametrize("cls", ["SlabToChannel", "SelectMiddleSlice"])
@pytest.mark.parametrize("include", [("input", "mask"), ["target"], ()])
def test_shapes_and_include_lists_are_the_owners(cls, shape, include):
    _run(cls, _entries(shape=shape), include=include)


def test_depth_rule_flattens_by_depth_when_asked():
    t = P.SlabToChannel()
    t._flatten_when = "depth_above_one"
    out = t(build(T, _entries(shape=(2, 1, 4, 3))))
    assert tuple(out["input"].data.shape) == (6, 1, 4, 1)
    t._flatten_when = "both"
    with pytest.raises(ValueError, match="_flatten_when"):
        t(build(T, _entries()))


@pytest.mark.parametrize("cls", ["SlabToChannel", "SelectMiddleSlice"])
def test_an_include_of_none_is_the_owners_type_error(cls):
    for tio, mod in ((owner_tio, owner), (T, P)):
        t = getattr(mod, cls)(include=("input",))
        t.include = None
        with pytest.raises(TypeError):
            t(build(tio, _entries()))
