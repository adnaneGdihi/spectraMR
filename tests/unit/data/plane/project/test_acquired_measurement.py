"""``AcquiredMeasurement`` against ``data/transforms/acquired_measurement.py``: every output
bitwise (interleaved or complex k-space, float32/float64, both phase-encode axes, ``kspace_raw``
first, a NaN in a line), the two guards, refusals, history and the applied record."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.acquired_measurement")

SHAPE = (10, 8, 3)


def _kspace(pe=-1, complex_=False, dtype=torch.float32, coils=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    if complex_:
        re, im = (torch.randn(coils, *SHAPE, generator=g, dtype=dtype) for _ in range(2))
        x = torch.complex(re, im)
    else:
        x = torch.randn(2 * coils, *SHAPE, generator=g, dtype=dtype)
    n = SHAPE[1] if pe == -1 else SHAPE[0]
    for d in range(SHAPE[2]):
        drop = torch.randperm(n, generator=g)[: n // 2]
        if pe == -1:
            x[:, :, drop, d] = 0
        else:
            x[:, drop, :, d] = 0
    return x


def _run(entries, pe):
    want = owner.AcquiredMeasurement(pe)(build(owner_tio, entries))
    got = P.AcquiredMeasurement(pe)(build(T, entries))
    return want, got


@pytest.mark.parametrize("pe", [-1, -2])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_every_output_is_the_owners_bitwise(pe, complex_, dtype):
    entries = {
        "kspace": ("scalar", _kspace(pe, complex_, dtype)),
        "input": ("scalar", torch.rand(1, *SHAPE)),
        "file_id": "f0",
    }
    assert_same(*_run(entries, pe))


def test_kspace_raw_is_read_first_and_a_nan_line_is_unacquired():
    raw = _kspace(-1, seed=1)
    raw[0, 3, 2, 1] = float("nan")
    entries = {"kspace": ("scalar", _kspace(-1)), "kspace_raw": ("scalar", raw)}
    want, got = _run(entries, -1)
    assert_same(want, got)
    assert got["mask"].data[0, :, 2, 1].sum() == 0


@pytest.mark.parametrize("file_id", ["f7", 7, None])
def test_the_guards_are_the_owners(file_id):
    empty = _kspace(-1)
    empty[:, :, :, 1] = 0
    full = torch.randn(4, *SHAPE)
    full[:, 4, :, :] = 0
    for x, pe in ((empty, -1), (full, -1)):
        entries = {"kspace": ("scalar", x)}
        if file_id is not None:
            entries["file_id"] = file_id
        with pytest.raises(ValueError) as w:
            owner.AcquiredMeasurement(pe)(build(owner_tio, entries))
        with pytest.raises(ValueError) as g:
            P.AcquiredMeasurement(pe)(build(T, entries))
        assert str(w.value) == str(g.value)


def test_refusals_and_the_applied_record_are_the_owners():
    for entries in (
        {"input": ("scalar", torch.rand(1, *SHAPE))},
        {"kspace": ("scalar", torch.randn(3, *SHAPE))},
    ):
        with pytest.raises(ValueError) as w:
            owner.AcquiredMeasurement(-1)(build(owner_tio, entries))
        with pytest.raises(ValueError) as g:
            P.AcquiredMeasurement(-1)(build(T, entries))
        assert str(w.value) == str(g.value)
    for pe in (None, 0, "x"):
        with pytest.raises(ValueError) as w:
            owner.AcquiredMeasurement(pe)
        with pytest.raises(ValueError) as g:
            P.AcquiredMeasurement(pe)
        assert str(w.value) == str(g.value)
    assert (
        P.AcquiredMeasurement(-2).applied_record() == owner.AcquiredMeasurement(-2).applied_record()
    )


@pytest.mark.parametrize("pe", [0, 1, -3])
def test_an_axis_changed_after_construction_raises_when_the_stage_is_built(pe):
    stage = P.AcquiredMeasurement(-1)
    stage.phase_encode_axis = pe
    entries = {"kspace": ("scalar", _kspace(-1))}
    with pytest.raises(ValueError, match="must be -1 or -2"):
        stage(build(T, entries))
