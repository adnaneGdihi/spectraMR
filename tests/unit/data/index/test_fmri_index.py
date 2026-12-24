"""Every record of the fMRI index has a split key of its own: its volume."""

from __future__ import annotations

from pathlib import Path

from spectramr.data.index.fmri_index import build_fmri_index
from spectramr.data.splits.split_utils import record_split_key


def test_each_record_is_keyed_on_its_own_volume(tmp_path: Path) -> None:
    for name in ("s0.nii", "s1.nii"):
        (tmp_path / name).touch()
    records = build_fmri_index(tmp_path, "*.nii")
    assert [record_split_key(r) for r in records] == [r["volume"] for r in records]
    assert len({record_split_key(r) for r in records}) == 2
