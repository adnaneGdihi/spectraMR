"""P6: the four lists naming which record key identifies the file (what each does today).

``FILE_KEYS`` (split key), the digest's file-name column, the ``MissingFileIdError`` hint keys
(error text) and ``_IDENTITY_KEYS`` (ESPIRiT cache key) differ in members and in order; the
middle two are ``spectramr_io``'s and are pinned here by behaviour. The digest feeds
stored split manifests, so the golden digest below must not move without a manifest migration.
"""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from spectramr.data.file_identity import MissingFileIdError, require_file_id
from spectramr.data.splits.split_guard import records_digest
from spectramr.data.splits.split_utils import (
    FILE_KEYS,
    normalise_identity,
    record_split_identity,
    record_split_key,
)

_FULL = {
    "relative_path": "R/one.nii",
    "primary_path": "P/two.nii",
    "file_id": "F3",
    "path": "Q/four.nii",
    "file": "five.nii",
    "input": "six.nii",
}

#: Digest of ``_GOLDEN_RECORDS`` as published today; stored manifests carry this construction.
_GOLDEN_RECORDS = [
    {"subject_id": "s1", "relative_path": "a/b/x.nii"},
    {"file_id": "f2", "path": "/r/y.nii"},
    "sub-03/anat/sub-03_T1w.nii.gz",
]
_GOLDEN_DIGEST = "7085e35d7dbf82607e689dfd6a457421ce2b2890c7f13cedeaa86424cf729096"


def _sha(rows: list[list[str]]) -> str:
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()




def test_p6_records_digest_golden_value_is_unchanged() -> None:
    assert records_digest(_GOLDEN_RECORDS) == _GOLDEN_DIGEST


def test_p6_records_digest_golden_rows_spelled_out() -> None:
    rows = [["f2", "y.nii"], ["s1", "a/b/x.nii"], ["sub-03", "sub-03_T1w.nii.gz"]]
    assert records_digest(_GOLDEN_RECORDS) == _sha(rows)


def test_p6_records_digest_is_order_independent_and_empty_is_the_hash_of_an_empty_list() -> None:
    assert records_digest(list(reversed(_GOLDEN_RECORDS))) == _GOLDEN_DIGEST
    assert records_digest([]) == _sha([])


#: id -> (keys removed from ``_FULL``, split key, digest file-name column)
_VARIANTS = {
    "AGREE_relative_path_wins__digest_keeps_the_whole_relative_path": (
        (),
        "R/one.nii",
        "R/one.nii",
    ),
    "AGREE_primary_path_second__digest_takes_its_basename": (
        ("relative_path",),
        "P/two.nii",
        "two.nii",
    ),
    "DISAGREE_file_id_before_path_in_split_key__path_before_file_id_in_digest": (
        ("relative_path", "primary_path"),
        "F3",
        "four.nii",
    ),
    "AGREE_file_id_alone": (("relative_path", "primary_path", "path"), "F3", "F3"),
    "DISAGREE_file_key_is_a_split_key_but_the_digest_does_not_read_it": (
        ("relative_path", "primary_path", "path", "file_id"),
        "five.nii",
        "",
    ),
    "DISAGREE_input_key_is_a_split_key_but_the_digest_does_not_read_it": (
        ("relative_path", "primary_path", "path", "file_id", "file"),
        "six.nii",
        "",
    ),
}


@pytest.mark.parametrize("case", sorted(_VARIANTS))
def test_p6_split_key_against_digest_column_for_one_record(case: str) -> None:
    removed, split_key, digest_name = _VARIANTS[case]
    record = {k: v for k, v in _FULL.items() if k not in removed}
    # The audit's identity is normalised; the split key and the digest keep the name as written.
    assert record_split_identity(record) == (normalise_identity(split_key), "file")
    assert record_split_key(record) == split_key
    assert records_digest([record]) == _sha([[split_key, digest_name]])


def test_p6_a_bids_label_in_the_file_name_becomes_the_split_key_but_not_the_digest_name() -> None:
    record = {"relative_path": "sub-07/anat/x.nii"}
    assert record_split_identity(record) == ("sub-07", "subject_label")
    assert records_digest([record]) == _sha([["sub-07", "sub-07/anat/x.nii"]])


def test_p6_error_hints_follow_their_own_order_and_leave_out_file_id_and_file() -> None:
    record = {
        "path": "Q",
        "synthetic_seed": 4,
        "primary_path": "P",
        "subject_id": "S",
        "relative_path": "R",
        "file": "f",
    }
    with pytest.raises(MissingFileIdError) as info:
        require_file_id(record, dataset="d", where="w")
    expected = (
        "{'primary_path': 'P', 'relative_path': 'R', 'path': 'Q', "
        "'subject_id': 'S', 'synthetic_seed': 4}"
    )
    assert expected in str(info.value)


def test_p6_a_record_with_only_a_file_key_gets_no_hint_and_is_shown_whole() -> None:
    with pytest.raises(MissingFileIdError) as info:
        require_file_id({"file": "f"}, dataset="d", where="w")
    assert "{'file': 'f'}" in str(info.value)


def test_p6_an_empty_string_file_id_is_missing() -> None:
    with pytest.raises(MissingFileIdError):
        require_file_id({"file_id": ""}, dataset="d", where="w")
