"""The plane writers' files stay byte-identical to those recorded in ``writer_digests.json``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("spectramr_io", exc_type=ImportError)
from tests.unit.data.plane.writers._writer_digest import compute

FROZEN = json.loads((Path(__file__).parent / "writer_digests.json").read_text())["digests"]


def test_files_match_the_frozen_digests(tmp_path):
    got = compute(tmp_path)
    assert set(got) == set(FROZEN), "a case was added or removed: regenerate with _writer_digest.py"
    assert {k: v for k, v in got.items() if FROZEN[k] != v} == {}
