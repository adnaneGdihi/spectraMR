"""The plane ``SFCConformalFMRIKeysWrapper`` against the owner's wrapper over the same items: for
every flag combination the same keys, values and dtypes on a dict item of plain tensors and on a
plane ``Subject`` of images; ``PLANE.dataset`` resolves it by the owner's name; the inner
dataset's read-plan identity, queue length and split records pass through (and stay absent when
the inner lacks them); it pickles for spawned workers."""

from __future__ import annotations

import itertools
import pickle

import pytest
import torch

pytest.importorskip("spectramr_io")

from spectramr.data.builders import sfc_conformal_fmri_keys_wrapper as owner_mod
from spectramr.data.plane.datasets import sfc_keys as plane_mod
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.chain_classes import PLANE

FLAGS = (
    "expose_cortex_flatten_grid",
    "expose_glm_design_matrix",
    "expose_scanner_id",
    "expose_site_id",
    "expose_field_strength",
)


class _Items(torch.utils.data.Dataset):
    def __init__(self, make):
        self.make = make

    def __len__(self):
        return 2

    def __getitem__(self, idx):
        return self.make(idx)


def _tensor_item(idx):
    g = torch.Generator().manual_seed(idx)
    return {
        "input": torch.rand(1, 8, 8, generator=g),
        "target": torch.rand(1, 8, 8, generator=g),
        "scanner": f"GE-{idx}",
        "site": f"site-{idx}",
        "field_strength": 1.5 + idx,
    }


def _image_item(idx):
    g = torch.Generator().manual_seed(idx)
    return Subject(input=ScalarImage(tensor=torch.rand(1, 8, 8, 1, generator=g)), vendor="Siemens")


def _assert_same(got, want):
    assert list(got.keys()) == list(want.keys())
    for key, w in want.items():
        g = got[key]
        if isinstance(w, torch.Tensor):
            assert (g.dtype, g.shape) == (w.dtype, w.shape), key
            assert torch.equal(g, w), key
        elif hasattr(w, "data"):
            assert torch.equal(g.data, w.data), key
        else:
            assert g == w, key


@pytest.mark.parametrize("make", [_tensor_item, _image_item])
@pytest.mark.parametrize("on", list(itertools.product([False, True], repeat=len(FLAGS))))
def test_items_carry_the_owners_keys(make, on):
    flags = dict(zip(FLAGS, on, strict=True))
    kw = {**flags, "field_strength_default": 3.0}
    want_ds = owner_mod.SFCConformalFMRIKeysWrapper(_Items(make), **kw)
    got_ds = plane_mod.SFCConformalFMRIKeysWrapper(_Items(make), **kw)
    assert len(got_ds) == len(want_ds)
    for i in range(len(want_ds)):
        _assert_same(got_ds[i], want_ds[i])


def test_the_plane_resolves_the_wrapper_by_the_owners_name():
    assert (
        PLANE.dataset("SFCConformalFMRIKeysWrapper")
        is plane_mod.SFCConformalFMRIKeysWrapper
    )


def test_the_inner_identity_passes_through_and_an_absent_one_stays_absent():
    inner = _Items(_tensor_item)
    inner._core, inner.digest = object(), "d"
    inner.dry_iter = lambda: ["shell"]
    inner.split_records = lambda: [{"file_id": "a"}]
    ds = plane_mod.SFCConformalFMRIKeysWrapper(inner, expose_scanner_id=True)
    assert ds._core is inner._core and ds.digest == "d"
    assert ds.dry_iter() == ["shell"] and ds.split_records() == [{"file_id": "a"}]

    bare = plane_mod.SFCConformalFMRIKeysWrapper(_Items(_tensor_item), expose_site_id=True)
    for name in ("_core", "dry_iter", "split_records", "index"):
        assert not hasattr(bare, name), name


def test_a_non_dict_item_passes_unchanged():
    ds = plane_mod.SFCConformalFMRIKeysWrapper(_Items(lambda i: (i, i)), expose_site_id=True)
    assert ds[1] == (1, 1)


def test_the_wrapper_pickles_for_spawned_workers():
    ds = plane_mod.SFCConformalFMRIKeysWrapper(_Items(_tensor_item), expose_scanner_id=True)
    _assert_same(pickle.loads(pickle.dumps(ds))[0], ds[0])
