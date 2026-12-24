"""Shared checks that a dataset runs its transform on a private copy of the item it built."""

from __future__ import annotations

import torch

from spectramr.data.plane.draws import draw_scope
from spectramr.data.plane.image import Image
from spectramr.data.plane.project.chain_bookkeeping import _NoOpTransform
from spectramr.data.plane.transform import Transform
from tests.unit.data.plane.collation._same import bits


class AddInPlace(Transform):
    """Planted violation: adds one to ``key``'s tensor in place."""

    def __init__(self, key: str = "input", **kwargs):
        super().__init__(**kwargs)
        self.key = key

    def apply_transform(self, subject):
        subject[self.key].data.add_(1)
        return subject


def images(subject) -> dict[str, torch.Tensor]:
    return {k: bits(v.data).clone() for k, v in subject.items() if isinstance(v, Image)}


def assert_same(got: dict, want: dict, where: str = "") -> None:
    assert list(got) == list(want), where
    for k, w in want.items():
        assert torch.equal(got[k], w), f"{where} {k}"


def moved(got: dict, raw: dict) -> set[str]:
    return {k for k, w in raw.items() if not torch.equal(got[k], w)}


def _read(ds, transform) -> dict[str, torch.Tensor]:
    ds.transform = transform
    with draw_scope("fresh", pass_index=0, seed=3):
        return images(ds[0])


def assert_runs_on_a_private_item(
    ds, key: str = "input", changed: frozenset[str] | None = None
) -> None:
    """``changed``: the entries the write lands on, ``{key}`` unless the transform runs per side."""
    raw = _read(ds, None)
    assert key in raw, sorted(raw)
    noop, write = _NoOpTransform(), AddInPlace(key)
    assert_same(_read(ds, noop), raw, "no-op")
    got = _read(ds, write)
    assert_same(got, _read(ds, lambda s: write(s)), "in-place")  # a non-plane callable: plain call
    assert moved(got, raw) == (changed or {key})
    assert_same(_read(ds, None), raw, "a later read")
