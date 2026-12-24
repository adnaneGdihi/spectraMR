"""The shells' two index calls lead with the picking option, and an empty refusal is no call."""

from __future__ import annotations

from typing import ClassVar

from spectramr.data.plane.datasets import _source
from spectramr.data.staging.plane_sources import PLANE_SOURCES


class _Index:
    calls: ClassVar[list] = []

    def __init__(self, kind, entries, options):
        self.calls.append(("new", kind, list(entries), options))

    @classmethod
    def refuse(cls, kind, options):
        cls.calls.append(("refuse", kind, options))


class _Native:
    DatasetIndex = _Index


def test_the_index_and_the_refusal_go_under_the_kind_with_its_member(monkeypatch):
    monkeypatch.setattr(_source, "native", _Native)
    _Index.calls = []
    src = PLANE_SOURCES["bids_paired"]
    _source.dataset_index(src, [], [("precision", "single")])
    _source.refuse(src, [("file_format", ".mgz")])
    assert _Index.calls == [
        ("new", "volume", [], [("layout", "images"), ("precision", "single")]),
        ("refuse", "volume", [("layout", "images"), ("file_format", ".mgz")]),
    ]


def test_nothing_to_refuse_calls_nothing(monkeypatch):
    monkeypatch.setattr(_source, "native", _Native)
    _Index.calls = []
    _source.refuse(PLANE_SOURCES["m4raw"], [])
    assert _Index.calls == []
