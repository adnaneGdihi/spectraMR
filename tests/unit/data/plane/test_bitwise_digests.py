"""The plane's outputs stay bitwise what they were when ``bitwise_digests.json`` was recorded
(the op families with the wheel before they became Rust stages, the ``queue+`` cases with
the queue before it moved to Rust): tensor bytes, history value types,
draw counters, the untouched input, error text, through ops, chains, the loader and the queue."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from tests.unit.data.plane._digest import SECTIONS, compute
from tests.unit.data.plane._digest_cases import op_cases

# At collection: its module-level twin reads the module tape, which is closed inside a test.
from tests.unit.data.plane.project import _parity  # noqa: F401

FROZEN = json.loads((Path(__file__).parent / "bitwise_digests.json").read_text())


def _owns(section: str, key: str) -> bool:
    if section == "ops":
        return key in op_cases(None)
    return key.startswith((f"{section}[", f"{section} "))


@pytest.mark.parametrize("section", list(SECTIONS))
def test_outputs_match_the_frozen_digests(section):
    got = compute(section)
    want = {k: v for k, v in FROZEN["digests"].items() if _owns(section, k)}
    assert set(want) == set(got), "a case was added or removed: regenerate with _digest.py"
    assert {k: v for k, v in got.items() if want[k] != v} == {}
