"""Subject-grouped splitting (cohort review 2026-09-02, T0.2).

The planted violation comes first: a flat file-level split DOES put one
subject's files on both sides of the boundary, which is the leak the grouped
partition exists to prevent.
"""

from __future__ import annotations

import pytest

from spectramr.data.splits.split_utils import record_split_key


def _key(name: str) -> str:
    return record_split_key(name)


def _subject_sets(items: list[str]) -> set[str]:
    return {_key(i) for i in items}


# --- the BIDS label a bare path is keyed on --------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sub-01_T1w.nii.gz", "sub-01"),
        ("sub-01/anat/sub-01_T2w.nii.gz", "sub-01"),
        ("/data/bids/sub-A1b2/ses-02/anat/sub-A1b2_ses-02_FLAIR.nii", "sub-A1b2"),
        ("2022_T101.h5", "2022_T101.h5"),
        ("file1000000.h5", "file1000000.h5"),
        ("resub-01_T1w.nii.gz", "resub-01_T1w.nii.gz"),
    ],
)
def test_a_bare_path_is_keyed_on_its_bids_label_else_itself(name: str, expected: str) -> None:
    assert record_split_key(name) == expected


# --- the planted violation: a file-level tail split straddles a subject ------------------


def test_a_file_level_tail_split_straddles_a_subject_and_the_grouped_split_does_not() -> None:
    """Three subjects x two contrasts, half held out: the retired file-level tail split took
    three files and cut sub-02 in two; the subject-grouped partition never does."""
    from spectramr.data.splits.resolve import identity_column, split_by_strategy
    from spectramr.data.splits.strategy_table import random_strategy

    files = [f"sub-{s:02d}_{c}.nii.gz" for s in (1, 2, 3) for c in ("T1w", "T2w")]
    assert _subject_sets(files[:3]) & _subject_sets(files[3:]) == {"sub-02"}
    columns = {"subject_id": identity_column(files, _key)}
    train, val, _, _ = split_by_strategy(files, columns, random_strategy(0.5), 0, naming="release")
    assert not (_subject_sets(train) & _subject_sets(val))
    assert sorted(train + val) == sorted(files)


def test_record_split_key_prefers_subject_then_file():
    from spectramr.data.splits.split_utils import record_split_key

    assert record_split_key({"patient_id": "p1", "primary_path": "a.h5"}) == "p1"
    assert record_split_key({"subject_id": "s1", "patient_id": "p1"}) == "s1"
    assert record_split_key({"primary_path": "a.h5"}) == "a.h5"


def test_a_record_with_no_identity_has_no_split_key():
    """The crate refuses it; the retired Python key was the record's address, so the digest of a
    split holding one changed from run to run."""
    from spectramr.data.splits.split_utils import record_split_key

    with pytest.raises(ValueError, match="no subject and no file"):
        record_split_key({"contrast": "T1w"})


def test_record_split_key_reads_paths_and_attributes():
    from pathlib import Path
    from types import SimpleNamespace

    from spectramr.data.splits.split_utils import record_split_key

    # A BIDS label in the file name groups the records that carry no subject id.
    assert record_split_key({"input": "/d/sub-07/anat/sub-07_T1w.nii.gz"}) == "sub-07"
    assert record_split_key("/d/sub-03_T2w.nii.gz") == "sub-03"
    assert record_split_key(Path("/d/vol_12.npy")) == "/d/vol_12.npy"
    assert record_split_key(SimpleNamespace(subject_id="p9", input_path="x")) == "p9"


def test_record_split_identity_names_its_source_and_agrees_with_the_split_key():
    from spectramr.data.splits.split_utils import (
        normalise_identity,
        record_split_identity,
        record_split_key,
    )

    cases = {
        "subject_field": {"patient_id": "p1", "primary_path": "sub-09_T1w.nii.gz"},
        "subject_label": {"primary_path": "/d/sub-09/anat/sub-09_T1w.nii.gz"},
        "file": {"primary_path": "2022_T101.h5"},
    }
    for source, record in cases.items():
        identity = record_split_identity(record)
        assert identity is not None and identity[1] == source
        assert identity[0] == normalise_identity(record_split_key(record))
    assert record_split_identity({"contrast": "T1w"}) is None


def test_an_m4raw_release_name_is_keyed_on_its_patient_and_a_blank_subject_is_no_subject():
    """The two rungs the crate's resolver adds over the retired Python one (#4750,
    #5135); the written key, which records_digest reads, is unchanged."""
    from spectramr.data.splits.split_utils import record_split_identity, record_split_key

    for record in ({"file_id": "2022061001_T101"}, "/d/2022061001_FLAIR02.h5"):
        assert record_split_identity(record) == ("2022061001", "m4raw_name")
    assert record_split_key({"file_id": "2022061001_T101"}) == "2022061001_T101"
    assert record_split_identity({"subject_id": "  ", "file_id": "a"}) == ("a", "file")
    with pytest.raises(ValueError, match="names patient '2022061001'"):
        record_split_identity({"subject_id": "p7", "file_id": "2022061001_T101"})


def test_subjects_differing_only_by_case_are_one_subject_to_the_audit_and_the_loader():
    """One casefolding rule: the crate's column (``subject_column``), the leakage audit and the
    split guard all read ``normalise_identity``, so ``Sub-01`` and `` sub-01`` are one subject."""
    from spectramr.data.splits.resolve import identity_column, split_by_strategy, subject_column
    from spectramr.data.splits.split_guard import SplitLeakError, assert_disjoint_subjects
    from spectramr.data.splits.split_leakage_partition import partition_leakage_report
    from spectramr.data.splits.split_utils import record_split_identity, record_split_key
    from spectramr.data.splits.strategy_table import random_strategy

    upper = {"subject_id": "Sub-01", "file_id": "a", "primary_path": "a.h5"}
    lower = {"subject_id": " sub-01", "file_id": "b", "primary_path": "b.h5"}
    assert record_split_identity(upper) == record_split_identity(lower) == ("sub-01", "subject_field")
    assert subject_column([upper, lower], "m.json") == identity_column([upper, lower]) == ["sub-01"] * 2
    # As written for records_digest and test_split.json, unchanged.
    assert record_split_key(upper) == "Sub-01"

    report = partition_leakage_report([upper], [lower], [])
    assert report.status == "leak" and "sub-01" in str(report.overlap)
    with pytest.raises(SplitLeakError):
        assert_disjoint_subjects({"train": [upper], "val": [lower]}, dataset="m.json")

    others = [{"subject_id": f"s{i}", "file_id": f"f{i}"} for i in range(8)]
    pool = [upper, lower, *others]
    columns = {"subject_id": subject_column(pool, "m.json")}
    train, val, _, _ = split_by_strategy(pool, columns, random_strategy(0.5), 0, naming="release")
    side = [x for x in (train, val) if upper in x]
    assert len(side) == 1 and lower in side[0]


def test_batched_identity_normalisation_matches_the_single_value_form() -> None:
    from spectramr.data.splits.split_utils import normalise_identities, normalise_identity

    values = [" Sub-01 ", "sub-01", "STRASSE", "Straße", 7, ""]
    assert normalise_identities(iter(values)) == [normalise_identity(v) for v in values]
    assert normalise_identities([]) == []
