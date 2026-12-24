"""Every record of the oracle bSSFP index has a split key of its own: its stack."""

from __future__ import annotations

from pathlib import Path

from spectramr.data.index.oracle_bssfp_index import build_oracle_bssfp_index
from spectramr.data.splits.split_utils import record_split_key


def test_each_record_is_keyed_on_its_own_stack(tmp_path: Path) -> None:
    for name in ("s0.nii", "s1.nii", "b0.nii"):
        (tmp_path / name).touch()
    records = build_oracle_bssfp_index(tmp_path, stack_glob="s*.nii", b0_map="b0.nii")
    assert [record_split_key(r) for r in records] == [r["stack"] for r in records]
    assert len({record_split_key(r) for r in records}) == 2
