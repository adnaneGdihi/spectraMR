"""Every record of the field-reference index has a split key of its own: its anatomy."""

from __future__ import annotations

from pathlib import Path

from spectramr.data.index.field_ref_index import build_field_ref_index
from spectramr.data.splits.split_utils import record_split_key


def test_each_record_is_keyed_on_its_own_anatomy(tmp_path: Path) -> None:
    for name in ("a0.nii", "a1.nii", "b0.nii"):
        (tmp_path / name).touch()
    records = build_field_ref_index(tmp_path, anatomy_glob="a*.nii", b0_map="b0.nii")
    assert [record_split_key(r) for r in records] == [r["target"] for r in records]
    assert len({record_split_key(r) for r in records}) == 2
