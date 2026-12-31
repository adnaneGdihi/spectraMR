"""Parity of the plane ``SliceVolumeDataset`` with its owner over the ``nifti`` and
``nifti_paired`` bases: the same window map, and per window the same keys in order, image classes,
dtypes, shapes, bytes, affines and aliasing (bitwise), whole-volume depth from the header or from a
record's ``shape`` (a transposed volume canonicalised), slab depths 1 and 2, ``redraw`` on and off;
the owner's out-of-range windows raise on both; another header format refused by name; under a
random base transform the loader's thread count (0, 1, 4) changes nothing."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.draws import draw_scope
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import KW, _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import _nii, _records, on_its_own_grid

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.slice_volume", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.plane.datasets import universal as plane_base  # noqa: E402

owner_wrap = twin(__name__, "spectramr.data.datasets.slice_dataset")
owner_mod = twin(__name__, "spectramr.data.datasets.universal_dataset")

NIFTI = {**KW, "io_strategy": "nifti"}


def _with_shape(root):
    """Records carrying ``shape``; the second volume is stored depth-first (canonicalised)."""
    recs = []
    for n, shape in enumerate([(6, 6, 4), (3, 8, 8)]):
        path = _nii(root / f"v{n}_T1.nii.gz", shape, np.float32, None, 40 + n)
        recs.append({"primary_path": path, "contrast": "T1", "shape": [1, *shape]})
    return recs


def _wrapped(recs, kw, **wrap):
    want = owner_wrap.SliceVolumeDataset(owner_mod.UniversalMRIDataset(recs, **kw), **wrap)
    route = "nifti_paired" if kw.get("paired_io_strategy") else "nifti"
    plane_ds = plane_base.UniversalMRIDataset(recs, **kw, route=route)
    got = plane_mod.SliceVolumeDataset(plane_ds, **wrap)
    return want, got


def _check(want, got, records=None):
    """``records`` are those of a paired set, whose targets keep the affines of their files."""
    assert got._index_map == want._index_map and len(got.dry_iter()) == len(want)
    for i in range(len(want)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
        except IndexError:
            with pytest.raises(IndexError):
                got[i]
            continue
        item = got[i]
        if records is not None:
            on_its_own_grid(w, item, records[got._index_map[i][0]])
        assert_same_item(item, w, exact=True)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("slab", [1, 2])
@pytest.mark.parametrize("redraw", [False, True])
def test_windows_match_the_owner_from_the_header(tmp_path, paired, slab, redraw):
    kw = {**NIFTI, "paired_io_strategy": "nifti" if paired else None}
    recs = _records(tmp_path, paired, False)
    if slab > 1:  # a 2-D file is one slice, so no window of depth 2 fits it (both sides raise)
        recs = [r for r in recs if not r["primary_path"].endswith("a_T1.nii")]
    _check(*_wrapped(recs, kw, slab_depth=slab, redraw=redraw), recs if paired else None)


def test_a_2d_file_cannot_form_a_slab_on_either_side(tmp_path):
    rec = [r for r in _records(tmp_path, False, False) if r["primary_path"].endswith("a_T1.nii")]
    with pytest.raises(ValueError, match="depth 1 < slab_depth 2"):
        owner_wrap.SliceVolumeDataset(owner_mod.UniversalMRIDataset(rec, **NIFTI), slab_depth=2)
    with pytest.raises(ValueError, match="depth 1 < slab_depth 2"):
        plane_mod.SliceVolumeDataset(
            plane_base.UniversalMRIDataset(rec, **NIFTI, route="nifti"), slab_depth=2
        )


@pytest.mark.parametrize("slab", [1, 2])
@pytest.mark.parametrize("canonical", [True, False])
def test_windows_match_the_owner_from_record_shapes(tmp_path, slab, canonical):
    want, got = _wrapped(
        _with_shape(tmp_path), NIFTI, slab_depth=slab, cache_size=1, canonicalize_axes=canonical
    )
    _check(want, got)


def test_a_4d_header_counts_windows_on_spatial_depth_not_channels(tmp_path):
    path = _nii(tmp_path / "v_T1.nii.gz", (8, 8, 5, 3), np.float32, None, 7)
    want, got = _wrapped([{"primary_path": path, "contrast": "T1"}], NIFTI)
    assert got._index_map == want._index_map == [(0, w) for w in range(5)]


def test_another_header_format_is_refused_by_name(tmp_path):
    base = plane_base.UniversalMRIDataset(_with_shape(tmp_path), **NIFTI, route="nifti")
    base.index = [{"primary_path": "/x/a.mgz"}]
    with pytest.raises(NotImplementedError, match=r"a '\.mgz' header"):
        plane_mod.SliceVolumeDataset(base)


def test_a_window_sees_the_same_volume_whichever_window_loaded_it(tmp_path):
    recs = _records(tmp_path, False, False)[1:2]
    base = plane_base.UniversalMRIDataset(
        recs, **NIFTI, transform=P.RandomNoise(std=5.0), route="nifti"
    )
    seen = []
    for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
        got = plane_mod.SliceVolumeDataset(base, slab_depth=1, cache_size=1)
        items = {}
        for i in order:
            with draw_scope(i, pass_index=0, seed=7):
                items[i] = got[i]["input"].data
        seen.append(items)
    for i in range(4):
        assert np.array_equal(seen[0][i].numpy(), seen[1][i].numpy()), i


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    recs = [
        r
        for r in _records(tmp_path, True, False)
        if r["primary_path"].endswith(("b_T2.nii.gz", "d_T2.nii.gz", "e_T1.nii"))
    ]
    base = plane_base.UniversalMRIDataset(
        recs,
        **{**NIFTI, "paired_io_strategy": "nifti"},
        transform=P.RandomNoise(std=5.0),
        route="nifti_paired",
    )
    got = plane_mod.SliceVolumeDataset(base, slab_depth=1, cache_size=1, redraw=True)
    runs = []
    for w in (0, 1, 4):
        with draw_scope("run", seed=7):
            runs.append(list(P.SubjectsLoader(got, batch_size=1, num_workers=w, shuffle=True)))
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


class _GatedBase:
    """Two 1x4x4x2 volumes; loading volume 0 blocks until ``release`` is set."""

    def __init__(self) -> None:
        import threading

        self.index = [{"shape": [1, 4, 4, 2]}, {"shape": [1, 4, 4, 2]}]
        self.release, self.loads = threading.Event(), []

    def __getitem__(self, i):
        import torch

        self.loads.append(i)
        if i == 0:
            assert self.release.wait(10)
        return P.Subject(input=P.ScalarImage(tensor=torch.full((1, 4, 4, 2), float(i))))


def test_a_volume_decode_does_not_hold_the_cache_lock():
    import threading

    base = _GatedBase()
    got = plane_mod.SliceVolumeDataset(base, canonicalize_axes=False)
    first = threading.Thread(target=got.__getitem__, args=(0,))
    twin = threading.Thread(target=got.__getitem__, args=(1,))
    first.start()
    while not base.loads:
        threading.Event().wait(0.01)
    twin.start()
    got[2]  # volume 1 loads while volume 0 is still decoding
    assert not base.release.is_set()
    base.release.set()
    first.join(10)
    twin.join(10)
    assert sorted(base.loads) == [0, 1], "a volume being loaded is decoded once"


@pytest.mark.parametrize(
    ("steps", "depth"),
    [
        ([("register_to_reference", {"kind": "translation"})], 14),
        ([("canonical_orientation", {})], 10),
        ([("normalise_to_template", {"template": "TEMPLATE"})], 12),
    ],
    ids=lambda v: v[0][0] if isinstance(v, list) else str(v),
)
def test_slices_are_counted_on_the_grid_the_steps_serve(tmp_path, steps, depth):
    """The scan is ``(20, 16, 10)``, its target ``(18, 24, 14)`` and the template 12 deep."""
    template = _nii(tmp_path / "t.nii.gz", (16, 16, 12), np.float32, None, 3)
    chain = P.Compose(
        [build_transform(n, **{k: template if v == "TEMPLATE" else v for k, v in kw.items()})
         for n, kw in steps]
    )  # fmt: skip
    record = {
        "primary_path": _nii(tmp_path / "a_T1.nii.gz", (20, 16, 10), np.float32, None, 1),
        "target_path": _nii(tmp_path / "b_T2.nii.gz", (18, 24, 14), np.float32, None, 2),
        "contrast": "T1",
        "target_contrast": "T2",
    }
    kw = {**NIFTI, "paired_io_strategy": "nifti", "transform": chain, "route": "nifti_paired"}
    sliced = plane_mod.SliceVolumeDataset(plane_base.UniversalMRIDataset([record], **kw))  # ty: ignore[invalid-argument-type]
    assert len(sliced) == depth


@pytest.mark.parametrize("depth", [6, 14])
def test_slices_are_counted_after_the_crop_or_pad(tmp_path, depth):
    """A file 10 slices deep, resampled to half its slices, then cropped or padded."""
    chain = P.Compose([P.Resample((1, 1, 2)), P.CropOrPad((16, 16, depth))])
    record = {"primary_path": _nii(tmp_path / "a_T1.nii.gz", (20, 16, 10), np.float32, None, 1),
              "contrast": "T1", "shape": [1, 20, 16, 10]}  # fmt: skip
    base = plane_base.UniversalMRIDataset([record], **NIFTI, transform=chain, route="nifti")
    sliced = plane_mod.SliceVolumeDataset(base)
    assert len(sliced) == depth
    assert sliced[depth - 1]["input"].data.shape == (1, 16, 16, 1)


def test_slab_depth_none_serves_each_volume_whole_and_depth_last(tmp_path):
    kw: dict[str, Any] = {**NIFTI, "route": "nifti"}
    base = plane_base.UniversalMRIDataset(_with_shape(tmp_path), **kw)
    ds = plane_mod.SliceVolumeDataset(base, slab_depth=None)
    assert len(ds) == len(ds.dry_iter()) == 2
    shapes = [
        next(iter(ds[i].get_images_dict(intensity_only=False).values())).data.shape for i in (0, 1)
    ]
    assert [tuple(s) for s in shapes] == [(1, 6, 6, 4), (1, 8, 8, 3)]
    assert ds[1]["slice_index"] == 0


def test_a_whole_scan_shorter_than_the_training_window_is_refused(tmp_path):
    """Padding it to the window would score the padding."""
    kw: dict[str, Any] = {**NIFTI, "route": "nifti"}
    base = plane_base.UniversalMRIDataset(_with_shape(tmp_path), **kw)
    with pytest.raises(ValueError, match="depth 3 < slab_depth 4"):
        plane_mod.SliceVolumeDataset(base, slab_depth=None, min_depth=4)
