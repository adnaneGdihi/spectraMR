"""The plane ``VendorTaggedDataset`` against the owner's wrapper on both M4Raw routes: the same
items, ``vendor_id`` last as an int64 0-d tensor; an entry the map lacks raises the owner's
``KeyError`` text, at build; the re-index moves the index digest and nothing else."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import _write, assert_same_item

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
tagged_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.vendor_tagged", exc_type=ImportError
)

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")
OwnerTagged = twin(__name__, "spectramr.data.datasets.vendor_tagging").VendorTaggedDataset

GROUPS = {("1001", "T1"): 2, ("1001", "T2"): 2, ("1002", "T1"): 2, ("1002", "T2"): 3}
ROUTES = {
    "single": ({"single_contrast": True}, "paths"),
    "cross": ({"single_contrast": False}, "target"),
}


@pytest.fixture
def files(tmp_path) -> list[Path]:
    out, seed = [], 200
    for (patient, contrast), reps in GROUPS.items():
        for r in range(1, reps + 1):
            seed += 1
            out.append(_write(tmp_path / f"{patient}_{contrast}{r:02d}.h5", seed))
    return out


@pytest.fixture(autouse=True)
def _owner_shift_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "nex_cache"))


def _datasets(files, route):
    kw = {**ROUTES[route][0], "coil_processing_mode": "none"}
    owner = owner_mod.M4RawRepetitionDataset(files, **kw)
    plane = plane_mod.M4RawRepetitionDataset(files, **kw)
    paths = [str(rec[ROUTES[route][1]][0]) for rec in plane.index]
    return owner, plane, {p: i % 2 for i, p in enumerate(paths)}


@pytest.mark.parametrize("route", ROUTES)
def test_items_equal_the_owners_wrapped_items(files, route):
    owner, plane, vendors = _datasets(files, route)
    want, got = OwnerTagged(owner, vendors), tagged_mod.VendorTaggedDataset(plane, vendors)
    assert len(got) == len(want) > 1
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact=True)
        vendor = got[i]["vendor_id"]
        assert (vendor.dtype, tuple(vendor.shape)) == (torch.int64, ())
        assert list(got[i].keys())[-1] == "vendor_id"


@pytest.mark.parametrize("route", ROUTES)
def test_an_entry_without_a_vendor_raises_the_owners_key_error_text(files, route):
    owner, plane, vendors = _datasets(files, route)
    missing = sorted(vendors)[-1]
    del vendors[missing]
    with pytest.raises(KeyError) as want:
        wrapped = OwnerTagged(owner, vendors)
        for i in range(len(wrapped)):
            wrapped[i]
    with pytest.raises(KeyError) as got:
        tagged_mod.VendorTaggedDataset(plane, vendors)
    assert str(got.value) == str(want.value)
    assert f"no vendor for {missing}; it is not in the split's manifest" in str(got.value)


@pytest.mark.parametrize("route", ROUTES)
def test_the_re_index_changes_the_digest_and_not_the_records(files, route):
    _, plane, vendors = _datasets(files, route)
    digest, records = plane.digest, plane.index
    tagged = tagged_mod.VendorTaggedDataset(plane, vendors)
    assert tagged.digest != digest
    assert tagged.index is records
    assert len(tagged) == len(plane)
    assert "vendor_id" not in list(plane[0].keys())
