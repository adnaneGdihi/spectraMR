"""``vendor_ids_by_path``: each record's vendor id, keyed by its record path and its staged path."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.data.index.vendor_ids import vendor_ids_by_path

_RECORDS = [
    {"primary_path": "/raw/a.h5", "vendor": "siemens"},
    {"primary_path": "/raw/b.h5", "vendor": "ge"},
]
_MAP = {"siemens": 0, "ge": 1}


def test_ids_are_keyed_by_record_and_staged_path() -> None:
    ids = vendor_ids_by_path(_RECORDS, [Path("/node/a.h5"), Path("/node/b.h5")], _MAP, 2)
    assert ids == {"/raw/a.h5": 0, "/node/a.h5": 0, "/raw/b.h5": 1, "/node/b.h5": 1}


def test_unknown_vendor_and_out_of_range_ids_raise() -> None:
    with pytest.raises(ValueError, match="philips"):
        vendor_ids_by_path(
            [{"primary_path": "/x.h5", "vendor": "philips"}], [Path("/x.h5")], _MAP, 2
        )
    with pytest.raises(ValueError, match="outside"):
        vendor_ids_by_path(_RECORDS, [Path("/a"), Path("/b")], {"siemens": 0, "ge": 2}, 2)
