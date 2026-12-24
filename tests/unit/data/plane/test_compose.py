"""``call_fresh`` equals the plain call bit for bit and a write lands on its own entry only."""

from __future__ import annotations

import pytest
import torch

from spectramr.data import plane as P
from spectramr.data.plane.compose import call_fresh, call_owned
from tests.unit.data.plane.datasets._fresh_call import AddInPlace, assert_same, images, moved


def _aliased():
    """A fresh fastMRI item's shape: ``input`` is the ``kspace`` object, ``target`` its tensor."""
    k = P.ScalarImage(tensor=torch.arange(8.0).reshape(1, 2, 4, 1))
    return P.Subject(kspace=k, input=k, target=P.ScalarImage(tensor=k.data))


TRANSFORMS = [
    AddInPlace("input"),
    P.Compose([AddInPlace("input")]),
    P.RescaleIntensity(include=["input"]),
    P.Compose([P.RescaleIntensity(include=["input"]), AddInPlace("input")]),
]


@pytest.mark.parametrize("transform", TRANSFORMS, ids=lambda t: repr(t)[:40])
def test_the_result_is_the_plain_calls_and_only_the_written_entry_moves(transform):
    raw = images(_aliased())
    want = images(transform(_aliased()))
    source = _aliased()
    out = images(call_fresh(transform, source))
    assert_same(out, want)
    assert moved(out, raw) == {"input"}
    assert moved(images(source), raw) == set()


@pytest.mark.parametrize(
    ("transform", "reached"),
    [
        (AddInPlace("input"), {"kspace", "input", "target"}),
        (P.RescaleIntensity(include=["input"]), {"kspace", "input"}),
    ],
)
def test_the_planted_owned_call_on_the_item_reaches_its_aliases(transform, reached):
    raw = images(_aliased())
    assert moved(images(call_owned(transform, _aliased())), raw) == reached


def test_copy_false_and_a_non_plane_callable_keep_the_plain_call():
    s = _aliased()
    assert call_fresh(AddInPlace("input", copy=False), s) is s
    assert call_fresh(lambda subject: subject, s) is s


def test_a_no_op_leaves_the_aliased_entries_on_one_buffer():
    from spectramr.data.plane.project.chain_bookkeeping import _NoOpTransform

    out = call_fresh(_NoOpTransform(), _aliased())
    assert len({out[k].data.data_ptr() for k in ("kspace", "input", "target")}) == 1


def test_a_plane_transform_takes_the_fresh_call_from_rust():
    transform = P.RescaleIntensity(include=["input"])
    assert callable(transform._plane_call_fresh)
    raw = images(_aliased())
    assert_same(images(transform._plane_call_fresh(_aliased())), images(transform(_aliased())))
    assert moved(images(transform._plane_call_fresh(_aliased())), raw) == {"input"}
