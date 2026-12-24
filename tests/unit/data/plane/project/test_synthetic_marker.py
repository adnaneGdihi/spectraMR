"""``SyntheticMarkerTransform`` against ``data/transforms/synthetic_marker.py`` given the owner's
centre draws: the marker to one float32 ulp (libm ``exp`` against torch's SLEEF), class, affine and
key order exact; native draws fixed per sample across passes; refusals."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.per_sample_seed import per_sample_generator

owner = twin(__name__, "spectramr.data.transforms.synthetic_marker")


def _entries(dtype=torch.float32, slice_index=None):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 12, 9, 2, generator=g).to(dtype)
    e = {"input": ("scalar", x), "file_id": "f1"}
    if slice_index is not None:
        e["slice_index"] = slice_index
    return e


KWS = [{"seed": 4}, {"run_seed": 9}, {"num_markers": 1, "sigma_px": 0.5}, {"amplitude": 1.5}]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("kw", KWS)
@pytest.mark.parametrize("slice_index", [None, 3])
def test_the_marker_is_the_owners_given_its_centres(dtype, kw, slice_index):
    e = _entries(dtype, slice_index)

    def run(owner, owner_tio):
        t = owner.SyntheticMarkerTransform(**kw)
        subject = build(owner_tio, e)
        gen = (torch.Generator().manual_seed(t.seed) if t.seed is not None
               else per_sample_generator(subject, "synthetic_marker", run_seed=t.run_seed))  # fmt: skip
        centres = torch.rand(t.num_markers, 2, generator=gen)
        return t(subject), centres

    want, centres = twin_run(run, owner, owner_tio)
    replay = {"SyntheticMarkerTransform": {"centres": centres}}
    got = native.plane_stage_apply(P.SyntheticMarkerTransform(**kw), build(T, e), None, replay)
    tol = 1e-6 * float(want["marker"].data.abs().max())
    assert_same(want, got, atol={"marker": tol}, history=False)


def test_native_dots_are_fixed_per_sample_and_differ_between_samples():
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        e = _entries()
        e["file_id"] = fid
        with T.draw_scope("s", pass_index=p, seed=1):
            outs.append(P.SyntheticMarkerTransform(run_seed=2)(build(T, e))["marker"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])


def test_refusals_are_the_owners():
    for kw in ({"num_markers": 0}, {"sigma_px": 0.0}):
        with pytest.raises(ValueError) as want:
            owner.SyntheticMarkerTransform(**kw)
        with pytest.raises(ValueError) as got:
            P.SyntheticMarkerTransform(**kw)
        assert str(got.value) == str(want.value)
    no_id = _entries()
    del no_id["file_id"]
    for e, err in ((no_id, ValueError), ({"target": ("scalar", torch.ones(1, 2, 2, 1))}, KeyError)):
        with pytest.raises(err) as want:
            owner.SyntheticMarkerTransform()(build(owner_tio, e))
        with pytest.raises(err) as got:
            P.SyntheticMarkerTransform()(build(T, e))
        assert str(got.value) == str(want.value)


def test_history_is_the_owners():
    kw = {"num_markers": 3, "run_seed": 2}
    want = owner.SyntheticMarkerTransform(**kw)(build(owner_tio, _entries()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = P.SyntheticMarkerTransform(**kw)(build(T, _entries()))
    assert history(want) == history(got)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float64])
def test_a_nan_input_gives_a_nan_marker_as_the_owners_amax(dtype):
    e = _entries(dtype)
    x = e["input"][1].clone()
    x[0, 1, 1, 0] = float("nan")
    e["input"] = ("scalar", x)
    want = owner.SyntheticMarkerTransform(seed=4)(build(owner_tio, e))["marker"].data
    got = P.SyntheticMarkerTransform(seed=4)(build(T, e))["marker"].data
    assert torch.isnan(want).all() and torch.isnan(got).all()
