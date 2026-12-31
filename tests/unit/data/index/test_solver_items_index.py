"""The manifest of the ``solver_items`` route."""

from __future__ import annotations

import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index, stated_items
from tests.unit.data import _solver_items as items


def test_every_record_carries_its_item_and_files(tmp_path) -> None:
    manifest = items.write(tmp_path, items.dti(), count=2)
    records = build_solver_items_index(manifest)
    assert [r["subject_id"] for r in records] == ["subject0", "subject1"]
    assert set(records[0]["item_paths"]) == {
        "arrays/b_values",
        "arrays/directions",
        "references/md",
    }
    assert [item.simulated for _, item in stated_items(manifest)] == [True, True]


def test_planted_no_manifest_raises() -> None:
    with pytest.raises(ValueError, match=r"set data\.source\.index_path"):
        build_solver_items_index(None)
