"""Surviving ``src/`` and ``scripts/`` import nothing from the doomed torchio-API set.

The set (``_doomed_imports.DOOMED``) is deleted package by package; each PR lowers the baseline and
the last one empties it. A new importer, a higher count, or a stale line all fail: the baseline is
shrink-only (non-negotiable 20), so a regeneration clamps growth to the recorded count.
"""

from __future__ import annotations

import functools

import pytest

from ._doomed_imports import scan
from ._fitness_lib import grown_measurements, load_baseline, ratchet, stale_entries

pytestmark = pytest.mark.architecture

BASELINE = "doomed_imports.txt"
HEADER = (
    "Surviving code importing the doomed data-layer set; shrink only (non-negotiable 20). "
    "Read by tests/architecture/test_doomed_import_closure.py."
)


@functools.cache
def _real() -> frozenset[str]:
    return frozenset(scan())


def test_no_new_import_of_the_doomed_set() -> None:
    new = sorted(ratchet(BASELINE, set(_real()), header=HEADER))
    assert not new, (
        "New import(s) of the doomed set; use the plane owner instead:\n  " + "\n  ".join(new)
    )


def test_no_import_count_grew() -> None:
    grown = grown_measurements(load_baseline(BASELINE), set(_real()))
    assert not grown, f"Import count(s) grew past the baseline (recorded, now): {grown}"


def test_the_baseline_has_no_stale_entry() -> None:
    stale = sorted(stale_entries(BASELINE, set(_real())))
    assert not stale, "The import is gone; delete the line:\n  " + "\n  ".join(stale)
