"""The table of kinds."""

import pytest

from spectramr.data.analysis import KINDS, get_kind


def test_every_kind_can_be_read_or_written() -> None:
    for kind in KINDS.values():
        assert kind.about and kind.suffixes and (kind.read or kind.write)
        assert kind.required <= kind.extras
    assert {k.name for k in KINDS.values() if k.timed} == {"series", "label_series", "mask_series"}
    assert KINDS["sequence"].write is None and KINDS["streamlines"].read is None


def test_an_unknown_kind_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match=r"unknown kind 'picture'; known: .*'volume'"):
        get_kind("picture")
