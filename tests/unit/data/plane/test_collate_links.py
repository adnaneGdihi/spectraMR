"""The default collate reads a dataset item's declared links (``Item.links``, carried on the
subject as ``_plane_links``): a group of linked images is stacked once and its members share that
buffer; keys without a link, or whose link no longer reads the same bytes, are stacked apart; a
link naming a key the subject does not hold is refused."""

from __future__ import annotations

import pytest
import torch

from tests.unit.data.plane.test_collate_characterisation import (
    assert_same,
    batches,
    fastmri_dataset,
    fastmri_files,
    reference,
)

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from spectramr.data.plane._native import native  # noqa: E402

LINKED = ("kspace", "input", "target")


def _ptr(batch, key) -> int:
    return batch[key]["data"].untyped_storage().data_ptr()


def _getitem(ds):
    loader = plane.SubjectsLoader(ds, batch_size=3)
    return batches(loader), [[ds[i] for i in range(b, b + 3)] for b in (0, 3)]


def _item_pass(ds):
    subjects = [ds[i] for i in range(len(ds))]
    loader = plane.SubjectsLoader(plane.SubjectsDataset(subjects), batch_size=3)
    return batches(loader), [subjects[0:3], subjects[3:6]]


@pytest.fixture
def ds(tmp_path):
    return fastmri_dataset(fastmri_files(tmp_path))


def test_the_fastmri_item_carries_its_links(ds):
    assert ds[0]._plane_links == [("input", "kspace"), ("target", "kspace")]


@pytest.mark.parametrize("route", [_getitem, _item_pass], ids=["getitem", "item_pass"])
def test_an_aliased_item_collates_to_one_buffer(ds, route):
    got, samples = route(ds)
    for batch, subjects in zip(got, samples, strict=True):
        assert_same(batch, reference(subjects))
        assert len({_ptr(batch, k) for k in LINKED}) == 1


def test_linked_keys_share_the_tensor_object_where_every_sample_did(ds):
    (batch, _), _ = _getitem(ds)
    data = [batch[k]["data"] for k in LINKED]
    assert data[1] is data[0] and data[2] is data[0]
    assert batch["input"] is not batch["kspace"]  # the image dicts stay distinct


def _plain(n: int, *, same_tensor: bool):
    g = torch.Generator().manual_seed(n)
    t = torch.randn(1, 4, 5, 2, generator=g)
    u = t if same_tensor else t.clone()
    return plane.Subject(a=plane.ScalarImage(tensor=t), b=plane.ScalarImage(tensor=u))


@pytest.mark.parametrize("same_tensor", [False, True], ids=["copies", "one_tensor_no_link"])
def test_a_non_aliased_item_does_not_share(same_tensor):
    subjects = [_plain(n, same_tensor=same_tensor) for n in range(3)]
    assert subjects[0]._plane_links == []
    batch = native.plane_collate(subjects)
    assert_same(batch, reference(subjects))
    assert _ptr(batch, "a") != _ptr(batch, "b")  # addresses alone never alias


def test_a_link_whose_keys_no_longer_read_the_same_bytes_is_stacked_apart(ds):
    subjects = [ds[i] for i in range(3)]
    t = subjects[1]["target"]["data"]
    subjects[1]["target"] = plane.ScalarImage(tensor=t + 1, affine=subjects[1]["target"].affine)
    assert subjects[1]._plane_links == [("input", "kspace"), ("target", "kspace")]
    batch = native.plane_collate(subjects)
    assert_same(batch, reference(subjects))
    assert _ptr(batch, "input") == _ptr(batch, "kspace") != _ptr(batch, "target")


def test_only_links_every_sample_declares_are_honoured(ds):
    subjects = [ds[i] for i in range(3)]
    subjects[2]._plane_links = [("target", "kspace")]
    batch = native.plane_collate(subjects)
    assert_same(batch, reference(subjects))
    assert _ptr(batch, "target") == _ptr(batch, "kspace") != _ptr(batch, "input")


@pytest.mark.parametrize(
    ("links", "error"),
    [
        ([("ghost", "kspace")], KeyError),
        ([("input", "ghost")], KeyError),
        ([("input", "input")], ValueError),
        ([("input", "kspace"), ("input", "target")], ValueError),
        ([("input", "target"), ("target", "input")], ValueError),
    ],
    ids=["missing_name", "missing_of", "self", "twice", "cycle"],
)
def test_a_links_entry_naming_a_missing_key_or_a_bad_chain_is_refused(ds, links, error):
    s = ds[0]
    before = s._plane_links
    with pytest.raises(error):
        s._plane_links = links
    assert s._plane_links == before


def test_links_travel_with_the_transform_copy_not_with_a_new_subject(ds):
    s = ds[0]
    assert s._plane_copy(False)._plane_links == s._plane_links
    assert s._plane_copy(True)._plane_links == s._plane_links
    assert plane.Subject(dict(s))._plane_links == []
