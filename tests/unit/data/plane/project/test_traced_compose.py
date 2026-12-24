"""``TracedCompose`` against ``data/transforms/traced_compose.py``: the chain's outputs and history,
the snapshot records member by member, and the precision lift/narrow at the boundary."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.core import snapshot_trace
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, kspace_entries, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.unit.data.plane.project.test_coil_subset import MAPS_ATOL

o_extent = twin(__name__, "spectramr.data.transforms.acquired_extent")
o_book = twin(__name__, "spectramr.data.transforms.chain_bookkeeping")
o_coils = twin(__name__, "spectramr.data.transforms.coil_subset")
owner = twin(__name__, "spectramr.data.transforms.traced_compose")


@pytest.fixture(autouse=True)
def _reset():
    yield
    configure_precision(PrecisionPlan())


def _members(mod_extent, mod_coils, mod_book):
    return [
        mod_extent.StampAcquiredExtent(),
        mod_coils.CoilSubset(keep=[0, 2]),
        mod_book._SyncSubjectAttributes(),
    ]


def _pair(boundary=False):
    want = owner.TracedCompose(_members(o_extent, o_coils, o_book))
    got = P.TracedCompose(_members(P, P, P))
    want.precision_boundary = got.precision_boundary = boundary
    return want, got


def _entries(aux=torch.float32):
    e = kspace_entries()
    e["aux"] = ("scalar", torch.linspace(-3, 3, 384).reshape(8, 8, 6, 1).to(aux))
    return e


def test_untraced_is_the_owners_chain():
    want, got = _pair()
    e = _entries()
    assert_same(want(build(owner_tio, e)), got(build(T, e)), atol=MAPS_ATOL)


def _trace(t, subject):
    with snapshot_trace.active(snapshot_trace.SnapshotTrace("train", 0, batched=False)) as tr:
        out = t(subject)
    tr.settle()
    return out, tr.stages


def test_snapshot_records_are_the_owners_member_by_member():
    want, got = _pair()
    e = _entries()
    out_w, rec_w = twin_run(_trace, want, build(owner_tio, e))
    out_g, rec_g = _trace(got, build(T, e))
    assert_same(out_w, out_g, atol=MAPS_ATOL)
    assert [s.name for s in rec_w] == [s.name for s in rec_g]
    for a, b in zip(rec_w, rec_g, strict=True):
        assert a.params == b.params, a.name
        assert list(a.tensors) == list(b.tensors), a.name
        for k in a.tensors:
            x, y = a.tensors[k], b.tensors[k]
            assert x.dtype == y.dtype and torch.allclose(x, y, rtol=0, atol=MAPS_ATOL.get(k, 0))


@pytest.mark.parametrize(
    ("plan", "dtype"),
    [
        (PrecisionPlan(mode="double", compute=torch.float32), torch.float64),
        (PrecisionPlan(mode="header"), torch.float16),
    ],
)
def test_precision_boundary_lifts_and_narrows_as_the_owner(plan, dtype):
    configure_precision(plan)
    want, got = _pair(boundary=True)
    e = _entries(dtype)
    out = got(build(T, e))
    assert out["aux"].data.dtype == (torch.float32 if dtype == torch.float64 else dtype)
    assert_same(want(build(owner_tio, e)), out, atol=MAPS_ATOL)


def _untouched(t, subject, run):
    before = {k: v.data.clone() for k, v in subject.items() if hasattr(v, "set_data")}
    run(t, subject)
    for k, v in before.items():
        assert subject[k].data.dtype == v.dtype and torch.equal(subject[k].data, v), k


@pytest.mark.parametrize("mode", ["plain", "traced", "double", "header", "python_step"])
def test_the_input_subject_is_untouched_on_every_path(mode):
    aux = {"double": torch.float64, "header": torch.float16}.get(mode, torch.float32)
    if mode in ("double", "header"):
        configure_precision(
            PrecisionPlan(mode="double", compute=torch.float32)
            if mode == "double"
            else PrecisionPlan(mode="header")
        )
    members = _members(P, P, P)
    if mode == "python_step":
        members.insert(1, P._ValDebugStats())
    got = P.TracedCompose(members)
    got.precision_boundary = mode in ("double", "header")
    run = _trace if mode == "traced" else (lambda t, s: t(s))
    _untouched(got, build(T, _entries(aux)), run)


def test_a_python_step_member_is_the_owners():
    want = owner.TracedCompose([o_extent.StampAcquiredExtent(), o_book._ValDebugStats()])
    got = P.TracedCompose([P.StampAcquiredExtent(), P._ValDebugStats()])
    e = _entries()
    assert_same(want(build(owner_tio, e)), got(build(T, e)), atol=MAPS_ATOL)


def _half_entries():
    e = _entries(torch.float16)
    e["kspace"] = ("scalar", e["input"][1].clone())
    return e


def test_half_mode_holds_complex_pairs_as_the_owner():
    configure_precision(PrecisionPlan(mode="half", kspace_normalized=True))
    want, got = _pair(boundary=True)
    e = _half_entries()
    assert_same(want(build(owner_tio, e)), got(build(T, e)), atol=MAPS_ATOL)


def test_half_mode_refuses_raw_kspace_as_the_owner():
    configure_precision(PrecisionPlan(mode="half"))
    for t, tio in zip(_pair(boundary=True), (owner_tio, T), strict=True):
        with pytest.raises(ValueError, match="without k-space normalization"):
            t(build(tio, _half_entries()))


def test_nested_in_a_compose_is_the_owners():
    want = owner_tio.Compose([owner.TracedCompose(_members(o_extent, o_coils, o_book))])
    got = T.Compose([P.TracedCompose(_members(P, P, P))])
    e = _entries()
    assert_same(want(build(owner_tio, e)), got(build(T, e)), atol=MAPS_ATOL)
