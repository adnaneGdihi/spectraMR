"""``_ResampleToReferenceTransform`` against ``data/transforms/resample_to_reference.py`` where the
two agree (one grid, one origin, an image without a position), and by its own rule where the scans
lie apart: the owner matched those by voxel."""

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
FAR[:3, 3] = [12.0, -3.0, 1.0]  # beside the 6 mm wide reference
NONE = np.eye(4)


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
def test_same_shape_without_a_position_is_left_to_the_chain(dtype):
    items = {
        "input": ("scalar", _x((1, 6, 5, 4)), NEAR),
        "maps": ("scalar", _x((2, 6, 5, 4), dtype), NONE),
        "target": ("scalar", _x((1, 6, 5, 4), dtype, 1), NEAR),
    }
    got = P._ResampleToReferenceTransform()(_subject(T, items))
    for name, (_, x, affine) in items.items():
        assert torch.equal(got[name].data, x) and np.array_equal(got[name].affine, affine)


@pytest.mark.parametrize("shape", [(1, 6, 5, 4), (1, 9, 3, 4)])
def test_scans_that_do_not_overlap_are_refused_with_the_step_that_aligns_them(shape):
    items = {"input": ("scalar", _x((1, 6, 5, 4)), NEAR), "target": ("scalar", _x(shape), FAR)}
    with pytest.raises(ValueError, match=r"'target' covers 0% of 'input'.*register_to_reference"):
        P._ResampleToReferenceTransform()(_subject(T, items))


@pytest.mark.parametrize("bare", ["input", "target"])
def test_two_shapes_of_which_one_has_no_position_are_refused(bare):
    at = {"input": NEAR, "target": NEAR, bare: NONE}
    shapes = {"input": (1, 6, 5, 4), "target": (1, 9, 3, 4)}
    items = {k: ("scalar", _x(shapes[k]), at[k]) for k in shapes}
    with pytest.raises(ValueError, match=f"{bare!r} has no position in space"):
        P._ResampleToReferenceTransform()(_subject(T, items))


@pytest.mark.parametrize("shape", [(1, 20, 20, 20), (1, 10, 24, 16)])
def test_a_structure_stays_at_its_place_in_space(shape):
    """A blob at one point of space, in a scan of another voxel size, corner and shape."""
    spacing = np.array([40.0, 48.0, 48.0]) / np.array(shape[1:])
    own = np.diag([*spacing, 1.0])
    own[:3, 3] = [-1.0, -3.0, 2.0]
    ref = np.diag([1.0, 1.5, 2.0, 1.0])
    point = np.array([17.0, 21.0, 22.0])

    def blob(shape, affine):
        at = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1) @ affine[:3, :3]  # ty: ignore[invalid-argument-type]
        return torch.from_numpy(np.exp(-((at + affine[:3, 3] - point) ** 2).sum(-1) / 50))[None]

    items = {
        "input": ("scalar", torch.zeros(1, 32, 24, 20), ref),
        "target": ("scalar", blob(shape[1:], own).float(), own),
    }
    out = P._ResampleToReferenceTransform()(_subject(T, items))["target"]
    x = out.data[0].double()
    at = [(x.sum([d for d in range(3) if d != k]) * torch.arange(x.shape[k])).sum() / x.sum() for k in range(3)]
    assert np.allclose(ref[:3, :3] @ np.array(at) + ref[:3, 3], point, atol=0.6)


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


@pytest.mark.parametrize(
    ("names", "ref"),
    [("kspace input image", "image"), ("kspace input", "input"), ("a kspace", "kspace"), ("b a", "b")],
)
def test_the_reference_is_the_first_known_name_or_the_first_image(names, ref):
    grids = {n: ((4, 4 + i, 2), NEAR) for i, n in enumerate(names.split())}
    assert P._ResampleToReferenceTransform()._steps(grids)[0] == ref


def test_one_image_is_unchanged():
    _run({"input": ("scalar", _x((1, 4, 4, 2)), FAR)})


@pytest.mark.parametrize(
    ("shape", "affine"),
    [((1, 6, 5, 4), NONE), ((1, 9, 3, 4), NEAR), ((1, 6, 5, 4), NEAR)],
    ids=["no_position", "resample", "same_grid"],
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


@pytest.mark.parametrize(
    ("shape", "affine", "kept"), [((1, 6, 5, 4), NEAR, True), ((1, 6, 5, 3), NEAR, False), ((1, 6, 5, 4), NONE, True)]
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
