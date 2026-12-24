"""The declared contrast filter (``data.pairing.contrasts`` / ``target_contrasts``) on a manifest.

The filter is an upper-cased substring match on each record's ``file_id``; both lists must match.
The paired route matches the ``contrast`` column exactly instead (``test_paired_partition``).
"""

from __future__ import annotations

import pytest

from spectramr.data.index.manifest_loader import ManifestLoader, select_contrasts
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.manifest_v1 import build_npy_manifest

pytestmark = pytest.mark.unit


def _records(*file_ids: str) -> list[dict]:
    return [{"file_id": f, "primary_path": f"/d/{f}.h5"} for f in file_ids]


def test_no_filter_keeps_every_record():
    recs = _records("a_T1w", "b_FLAIR")
    assert select_contrasts(recs, None, None) == recs


def test_the_match_is_a_case_insensitive_substring():
    recs = _records("sub-01_T1w", "sub-01_t2w", "sub-01_FLAIR")
    assert [r["file_id"] for r in select_contrasts(recs, ["t1w", "T2W"], None)] == [
        "sub-01_T1w",
        "sub-01_t2w",
    ]


def test_input_and_target_contrasts_must_both_match():
    recs = _records("x_T1w_to_T2w", "x_T1w_to_FLAIR", "x_T2w_to_T2w")
    kept = select_contrasts(recs, ["T1w"], ["T2w"])
    assert [r["file_id"] for r in kept] == ["x_T1w_to_T2w"]


def test_m4raw_filename_tokens_are_t1_t2_flair_not_t1w():
    """M4Raw ships ``<subject>_T101.h5`` / ``<subject>_FLAIR01.h5``: ``T1`` matches, ``T1w``
    matches nothing, so the NIfTI token on an M4Raw arm empties the pool (and the loader then
    raises "Train split is empty" rather than training on nothing)."""
    recs = _records("2022061203_T101", "2022061203_T201", "2022061401_FLAIR01")
    kept = select_contrasts(recs, ["T1", "T2"], None)
    assert {r["file_id"] for r in kept} == {"2022061203_T101", "2022061203_T201"}
    assert select_contrasts(recs, ["T1w"], None) == []


def test_the_loader_filters_a_v1_manifest_before_it_splits(tmp_path):
    build_npy_manifest(tmp_path, subjects=4, contrast="FLAIR")
    both = build_npy_manifest(tmp_path, subjects=4, contrast="T1w")
    cfg = DataConfigStub(
        dataset_type="kspace",
        index_path=str(both),
        validation_index_path=None,
        split_strategy="random",
        validation_split=0.25,
        contrasts=["FLAIR"],
    )
    out = ManifestLoader.load_index(cfg, 0)
    assert len(out.train) + len(out.val) == 8
    assert all("FLAIR" in r["file_id"] for r in out.train + out.val)


def test_a_filter_matching_nothing_raises_instead_of_training_on_nothing(tmp_path):
    cfg = DataConfigStub(
        dataset_type="kspace",
        index_path=str(build_npy_manifest(tmp_path)),
        validation_index_path=None,
        split_strategy="random",
        validation_split=0.25,
        contrasts=["FLAIR"],
    )
    with pytest.raises((RuntimeError, ValueError)):
        ManifestLoader.load_index(cfg, 0)
