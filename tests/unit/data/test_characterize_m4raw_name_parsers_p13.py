"""P13: the M4Raw file-name grammar parsed five ways (what each does today, on the same names).

Parsers: ``contrast_grid.parse_m4raw_stem`` (regex, raises), ``m4raw_identity.parse_m4raw_file_id``
(suffix strip, degrades to a group of one), ``m4raw_dataset.contrast_index_for_filename``
(substring search), ``M4RawSource._subject_id`` (split at the first underscore, after
``path_group_key``) and the ``rpartition`` in the coil-map quality CSV. PR #4750 changes the same
grouping, so a later diff of this file shows which behaviour moved.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from spectramr.data.index.contrast_grid import parse_m4raw_stem
from spectramr.data.index.m4raw_identity import parse_m4raw_file_id, path_group_key
from spectramr.data.m4raw.coil_map_quality import write_quality_csv
from spectramr.data.m4raw.constants import contrast_index_for_filename
from spectramr.data.sources.m4raw_source import M4RawSource

RAISES = "RAISES"


def _grid(name: str) -> object:
    try:
        return parse_m4raw_stem(name)
    except ValueError:
        return RAISES


def _identity(name: str) -> tuple[str, str, str, str]:
    return tuple(parse_m4raw_file_id(name.split(".")[0]))  # type: ignore[return-value]


def _source_subject(name: str) -> str:
    return M4RawSource._subject_id(path_group_key(Path(name)))


#: id -> (file name, grid, identity, contrast_index, source subject, path_group_key)
_CASES = {
    "AGREE_canonical_name": (
        "2022091411_T201.h5",
        ("2022091411", "T2", 1),
        ("2022091411", "T2", "01", "2022091411_T2"),
        1,
        "2022091411",
        "2022091411_T2",
    ),
    "AGREE_flair_and_double_extension": (
        "2022091411_FLAIR02.nii.gz",
        ("2022091411", "FLAIR", 2),
        ("2022091411", "FLAIR", "02", "2022091411_FLAIR"),
        2,
        "2022091411",
        "2022091411_FLAIR",
    ),
    "AGREE_pd_contrast_is_parsed_though_m4raw_ships_none": (
        "2022091411_PD01.h5",
        ("2022091411", "PD", 1),
        ("2022091411", "PD", "01", "2022091411_PD"),
        3,
        "2022091411",
        "2022091411_PD",
    ),
    "DISAGREE_subject_with_underscore__source_splits_at_the_first_underscore": (
        "site_a_2022_T101.h5",
        ("site_a_2022", "T1", 1),
        ("site_a_2022", "T1", "01", "site_a_2022_T1"),
        0,
        "site",
        "site_a_2022_T1",
    ),
    "DISAGREE_bids_like_subject_with_underscore__source_returns_sub": (
        "sub_01_T101.h5",
        ("sub_01", "T1", 1),
        ("sub_01", "T1", "01", "sub_01_T1"),
        0,
        "sub",
        "sub_01_T1",
    ),
    "DISAGREE_contrast_token_inside_the_subject__substring_search_reads_t1_not_t2": (
        "T1site_2022_T201.h5",
        ("T1site_2022", "T2", 1),
        ("T1site_2022", "T2", "01", "T1site_2022_T2"),
        0,
        "T1site",
        "T1site_2022_T2",
    ),
    "DISAGREE_lowercase_contrast__grid_uppercases_identity_keeps_case": (
        "2022091411_t201.h5",
        ("2022091411", "T2", 1),
        ("2022091411", "t2", "01", "2022091411_t2"),
        1,
        "2022091411",
        "2022091411_t2",
    ),
    "DISAGREE_no_underscore_name__grid_raises_identity_reads_t1_as_the_subject": (
        "T101.h5",
        RAISES,
        ("T1", "", "01", "T1"),
        0,
        "T1",
        "T1",
    ),
    "DISAGREE_leading_underscore__grid_raises_identity_keeps_underscore_t1_as_subject": (
        "_T101.h5",
        RAISES,
        ("_T1", "", "01", "_T1"),
        0,
        "",
        "_T1",
    ),
    "DISAGREE_no_repetition_digits__grid_raises_group_keys_differ_by_one_underscore": (
        "2022091411_T2.h5",
        RAISES,
        ("2022091411_T2", "", "", "2022091411_T2"),
        1,
        "2022091411",
        "2022091411_",
    ),
    "DISAGREE_trailing_token__grid_raises_identity_degrades_substring_still_finds_t2": (
        "2022091411_T201_extra.h5",
        RAISES,
        ("2022091411_T201_extra", "", "", "2022091411_T201_extra"),
        1,
        "2022091411",
        "2022091411_T201_ext",
    ),
    "DISAGREE_unrelated_name__identity_group_is_the_name_path_group_key_truncates_it": (
        "scan.h5",
        RAISES,
        ("scan", "", "", "scan"),
        None,
        "sc",
        "sc",
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_p13_five_parsers_on_one_name(case: str) -> None:
    name, grid, identity, contrast_index, source_subject, group_key = _CASES[case]
    assert _grid(name) == grid
    assert _identity(name) == identity
    assert contrast_index_for_filename(name) == contrast_index
    assert _source_subject(name) == source_subject
    assert path_group_key(Path(name)) == group_key


def test_p13_malformed_name_the_grid_names_the_file_and_the_grammar() -> None:
    with pytest.raises(ValueError, match=r"'scan.h5' is not an M4Raw '<subject>_<contrast><rep>'"):
        parse_m4raw_stem("scan.h5")


def test_p13_malformed_name_identity_and_path_group_key_give_two_different_groups() -> None:
    assert _identity("scan.h5")[3] == "scan"
    assert path_group_key(Path("scan.h5")) == "sc"


def test_p13_two_names_one_group_under_path_group_key_but_two_under_identity() -> None:
    a, b = "2022091411_T2.h5", "2022091411_T3.h5"
    assert path_group_key(Path(a)) == path_group_key(Path(b)) == "2022091411_"
    assert _identity(a)[3] != _identity(b)[3]


def test_p13_coil_map_quality_csv_splits_the_stored_file_id_at_the_last_underscore(
    tmp_path: Path,
) -> None:
    file_ids = ["2022091411_T201", "site_a_2022_T101", "scan", "2022091411_T2"]
    for i, file_id in enumerate(file_ids):
        torch.save({"meta": {"file_id": file_id, "shape": [1]}}, tmp_path / f"f{i}.pt")
    with write_quality_csv(tmp_path).open() as handle:
        rows = [(r["patient"], r["contrast"]) for r in csv.DictReader(handle)]
    assert rows == [
        ("2022091411", "T201"),  # keeps the repetition digits: grid would give T2
        ("site_a_2022", "T101"),  # keeps the whole subject: M4RawSource would give "site"
        ("", "scan"),  # no underscore: the name lands in the contrast column
        ("2022091411", "T2"),
    ]
