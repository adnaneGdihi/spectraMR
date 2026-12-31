"""``PhysicsSynchronization`` against ``data/transforms/physics_sync.py``: the interleaved
k-space to FFT rounding for complex, real, float64 and integer sources (new or replaced key),
refusals, history and the applied record."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio, recorded
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.physics_sync")

SHAPE = (10, 8, 3)


def _source(dtype):
    g = torch.Generator().manual_seed(0)
    if dtype.is_complex:
        return torch.randn(2, *SHAPE, generator=g, dtype=dtype)
    if dtype.is_floating_point:
        return torch.randn(2, *SHAPE, generator=g, dtype=dtype)
    return torch.randint(0, 200, (1, *SHAPE), generator=g).to(dtype)


@pytest.mark.parametrize(
    "dtype",
    [torch.complex64, torch.complex128, torch.float32, torch.float64, torch.uint8, torch.int16],
)
@pytest.mark.parametrize("kspace_key", ["kspace", "fresh"])
def test_the_kspace_is_the_owners(dtype, kspace_key):
    entries = {
        "input": ("scalar", _source(dtype)),
        "kspace": ("scalar", torch.rand(4, *SHAPE)),
        "name": "s0",
    }
    kw = {"source_key": "input", "kspace_key": kspace_key}
    want = owner.PhysicsSynchronization(**kw)(build(owner_tio, entries))
    if kspace_key == "fresh":  # else ``kspace`` is the output
        entries = recorded(want, entries, "kspace")
    got = P.PhysicsSynchronization(**kw)(build(T, entries))
    double = dtype in (torch.complex128, torch.float64)
    tol = (1e-12 if double else 2e-6) * (
        100 if not dtype.is_floating_point and not dtype.is_complex else 1
    )
    assert_same(want, got, atol={kspace_key: tol})


def test_refusals_and_the_applied_record_are_the_owners():
    entries = {"target": ("scalar", torch.rand(1, *SHAPE)), "name": "s0"}
    with pytest.raises(KeyError) as w:
        owner.PhysicsSynchronization(source_key="input")(build(owner_tio, entries))
    with pytest.raises(KeyError) as g:
        P.PhysicsSynchronization(source_key="input")(build(T, entries))
    assert str(w.value) == str(g.value)
    for kw in ({"source_key": "input", "fft_norm": "backward"}, {"source_key": ""}):
        with pytest.raises(ValueError) as w:
            owner.PhysicsSynchronization(**kw)
        with pytest.raises(ValueError) as g:
            P.PhysicsSynchronization(**kw)
        assert str(w.value) == str(g.value)
    kw = {"source_key": "input", "kspace_key": "k"}
    assert (
        P.PhysicsSynchronization(**kw).applied_record()
        == owner.PhysicsSynchronization(**kw).applied_record()
    )
