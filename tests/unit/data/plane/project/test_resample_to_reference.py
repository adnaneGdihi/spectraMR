"""``_ResampleToReferenceTransform`` against ``data/transforms/resample_to_reference.py``: every
branch bitwise (relabel, affine-aware resample, crop/pad), the key order ``add_image`` leaves,
LabelMaps rebuilt as ScalarImages, the reference priority, and the history the inner ``Resample``
writes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.resample_to_reference")

NEAR = np.diag([1.0, 1.2, 2.0, 1.0])
FAR = NEAR.copy()
FAR[:3, 3] = [12.0, -3.0, 1.0]


def _x(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(*shape, generator=g) * 50
    return x.to(dtype) if not dtype.is_complex else torch.complex(x, x.flip(1)).to(dtype)


def _subject(tio, items):
    out = {}
    for name, (kind, x, affine) in items.items():
        cls = tio.ScalarImage if kind == "scalar" else tio.LabelMap
        out[name] = cls(tensor=x.clone(), affine=affine.copy())
    out["name"] = "s"
    return tio.Subject(out)


def _history(out):
    def arg(v):
        if hasattr(v, "spatial_shape"):  # the reference image the inner Resample targets
            return ("image", tuple(v.data.shape), str(v.data.dtype), np.asarray(v.affine).tolist())
        return v

    return [(n, {k: arg(v) for k, v in dict(a).items()}) for n, a in out.applied_transforms]


def _run(items):
    want = owner._ResampleToReferenceTransform()(_subject(owner_tio, items))
    got = P._ResampleToReferenceTransform()(_subject(T, items))
    assert_same(want, got, history=False)
    assert _history(want) == _history(got)
    return got


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.complex64])
def test_same_shape_far_affine_takes_the_reference_affine_and_moves_last(dtype):
    got = _run({
        "input": ("scalar", _x((1, 6, 5, 4)), NEAR),
        "seg": ("label", _x((1, 6, 5, 4), dtype).real.gt(25).to(dtype), FAR),
        "target": ("scalar", _x((2, 6, 5, 4), dtype, 1), NEAR),
    })  # fmt: skip
    assert list(got.keys())[-1] == "seg" and type(got["seg"]).__name__ == "ScalarImage"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.complex64])
@pytest.mark.parametrize(
    "shape", [(1, 9, 3, 4), (1, 4, 8, 7), (2, 8, 5, 4), (1, 3, 2, 1), (1, 5, 6, 3)]
)
def test_far_affine_crops_and_pads_as_the_owner(shape, dtype):
    _run({
        "seg": ("label", _x(shape, dtype, 2), FAR),
        "input": ("scalar", _x((1, 6, 5, 4)), NEAR),
        "target": ("scalar", _x(shape, dtype, 3), FAR),
    })  # fmt: skip


@pytest.mark.parametrize("shape", [(1, 9, 3, 4), (1, 4, 8, 7)])
def test_close_affine_resamples_as_the_owner_and_records_it(shape):
    near = NEAR.copy()
    near[:3, 3] = [0.5, -0.25, 1.0]
    got = _run({
        "input": ("scalar", _x((1, 6, 5, 4)), NEAR),
        "target": ("scalar", _x(shape, seed=4), near),
        "seg": ("label", _x(shape, seed=5).gt(25).float(), near),
    })  # fmt: skip
    assert [n for n, _ in got.applied_transforms] == [
        "Resample", "Resample", "_ResampleToReferenceTransform"
    ]  # fmt: skip


@pytest.mark.parametrize("ref", ["image", "input", "kspace", "zz"])
def test_reference_priority_is_the_owners(ref):
    items = {k: ("scalar", _x((1, 4, 4, 2), seed=i), FAR) for i, k in enumerate(("aa", ref))}
    items["other"] = ("scalar", _x((1, 6, 3, 2), seed=9), NEAR)
    _run(items)


def test_one_image_is_unchanged():
    _run({"input": ("scalar", _x((1, 4, 4, 2)), FAR)})


@pytest.mark.parametrize(
    ("shape", "affine"),
    [((1, 6, 5, 4), FAR), ((1, 9, 3, 4), FAR), ((1, 9, 3, 4), NEAR), ((1, 6, 5, 4), NEAR)],
    ids=["relabel", "crop_pad", "resample", "same_grid"],
)
def test_the_input_subject_is_untouched(shape, affine):
    items = {"seg": ("label", _x(shape), affine), "input": ("scalar", _x((1, 6, 5, 4)), NEAR)}
    s, before = _subject(T, items), _subject(T, items)
    P._ResampleToReferenceTransform()(s)
    assert_same(before, s, history=False)
    assert not s.applied_transforms and type(s["seg"]).__name__ == "LabelMap"


def test_a_chain_step_on_one_grid_copies_no_image(monkeypatch):
    image = ("scalar", _x((1, 6, 5, 4)), NEAR)
    s, copies = _subject(T, {"input": image, "target": image}), []
    monkeypatch.setattr(T.Subject, "_plane_materialize", lambda _: copies.append(1))
    P._ResampleToReferenceTransform()._plane_call_owned(s)
    assert not copies


def test_the_stage_refuses_an_unknown_option():
    s = _subject(T, {"input": ("scalar", _x((1, 4, 4, 2)), FAR)})
    from spectramr.data.plane._native import native
    from spectramr.data.plane.project.resample_to_reference import _REPLACE

    with pytest.raises(ValueError, match='has no option "mode"'):
        native.plane_stage_apply(
            _REPLACE, s, {"name": "input", "reference": "input", "crop_pad": True, "mode": 1}
        )


@pytest.mark.parametrize(
    ("shape", "affine", "kept"), [((1, 6, 5, 4), NEAR, True), ((1, 6, 5, 3), NEAR, False), ((1, 6, 5, 4), FAR, False)]
)
def test_the_device_hook_says_no_exactly_when_the_walk_replaces_an_image(shape, affine, kept) -> None:
    items = {
        "input": ("scalar", _x((1, 6, 5, 4)), NEAR),
        "target": ("scalar", _x(shape, seed=1), affine),
    }
    images = {k: (tuple(x.shape), a) for k, (_, x, a) in items.items()}
    assert P._ResampleToReferenceTransform()._plane_keeps(images) is kept
    before = _subject(T, items)
    after = P._ResampleToReferenceTransform()(before)
    same = all(
        after[k].data.shape == before[k].data.shape
        and torch.equal(after[k].data, before[k].data)
        and np.array_equal(after[k].affine, before[k].affine)
        for k in items
    )
    assert same is kept
