"""``make_resolve``, ``test_pass_rows`` and ``test_pass_saliency`` hold what was split from their parents."""

from __future__ import annotations

import pytest

from spectramr.pipelines.make_resolve import _loader_shuffles, _resolve_split
from spectramr.pipelines.test_pass_rows import case_id, final_eval_from_rows
from spectramr.pipelines.test_pass_saliency import LINE_SALIENCY_CSV


def test_resolve_split_refuses_an_unknown_split() -> None:
    with pytest.raises(ValueError):
        _resolve_split("nope")
    assert _loader_shuffles(object()) is None


def test_case_id_and_final_eval_pair_rows_by_identity(tmp_path) -> None:
    rows = tmp_path / "rows.csv"
    rows.write_text("subject_id,slice_index,batch_index,psnr\ns1,3,0,30.5\n", encoding="utf-8")
    assert case_id({"subject_id": "s1", "slice_index": "3"}) == "s1/3"
    assert final_eval_from_rows(rows) == {"psnr": {"s1/3": 30.5}}
    assert LINE_SALIENCY_CSV.endswith(".csv")
