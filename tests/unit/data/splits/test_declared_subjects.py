"""Stamping the patient a file name declares, before any split.

The planted violation comes first: keyed on the file, a sorted M4Raw index puts one patient's
contrasts on both sides of the validation boundary. A registered ``m4raw`` type must parse every
name; any other type groups the records named exactly as the M4Raw release names files and leaves
every other record keyed exactly as before.
"""

from __future__ import annotations

import pytest

from spectramr.data.splits.declared_subjects import (
    NAMING_BY_DATASET_TYPE,
    DeclaredSubjectError,
    naming_for,
    with_declared_subjects,
)
from spectramr.data.splits.resolve import identity_column, split_by_strategy
from spectramr.data.splits.split_guard import (
    SplitLeakError,
    assert_disjoint_subjects,
    records_digest,
)
from spectramr.data.splits.split_utils import record_split_identity, record_split_key
from spectramr.data.splits.strategy_table import random_strategy


def _split(index: list[dict[str, str]], fraction: float):
    columns = {"subject_id": identity_column(index, record_split_key)}
    train, val, _, _ = split_by_strategy(index, columns, random_strategy(fraction), 0, naming="release")
    return train, val


def _m4raw_index() -> list[dict[str, str]]:
    """128 patients x 8 files, sorted, no subject field: the shape of an M4Raw manifest."""
    return [
        {"primary_path": f"/d/{p}_{c}{r:02d}.h5", "file_id": f"{p}_{c}{r:02d}"}
        for p in range(2022061001, 2022061129)
        for c, n in (("FLAIR", 2), ("T1", 3), ("T2", 3))
        for r in range(1, n + 1)
    ]


def _patients(records: list[dict[str, str]]) -> set[str]:
    return {r["file_id"].split("_")[0] for r in records}


def test_m4raw_split_keyed_on_the_file_puts_one_patient_on_both_sides() -> None:
    train, val = _split(_m4raw_index(), 0.1)
    assert _patients(train) & _patients(val)


@pytest.mark.parametrize("dataset_type", ["m4raw", "kspace", "image", None])
def test_m4raw_split_keyed_on_the_patient_keeps_each_patient_on_one_side(dataset_type) -> None:
    index = with_declared_subjects(_m4raw_index(), dataset_type)
    assert index[0]["subject_id"] == "2022061001"
    train, val = _split(index, 0.1)
    assert {r["subject_id"] for r in train}.isdisjoint({r["subject_id"] for r in val})
    assert len(train) + len(val) == 1024 and len(val) == 13 * 8


#: fastMRI, BIDS and Leiden names, and records with a subject field: their keys on dev.
_OTHER_RECORDS = [
    ({"primary_path": "/d/sub-07/anat/sub-07_T1w.nii.gz"}, "sub-07"),
    ({"relative_path": "sub-0001/ses-01/anat/sub-0001_ses-01_run-1_T1w.nii.gz"}, "sub-0001"),
    ({"primary_path": "/d/sub-0001_ses-01.h5"}, "sub-0001"),
    ({"subject_id": "p9", "primary_path": "/d/x.h5"}, "p9"),
    ({"patient_id": 7, "primary_path": "/d/y.h5"}, "7"),
    ({"primary_path": "/d/file1000000.h5"}, "/d/file1000000.h5"),
    (
        {
            "primary_path": "/d/file_brain_AXT1_201_6002717.h5",
            "file_id": "file_brain_AXT1_201_6002717",
        },
        "/d/file_brain_AXT1_201_6002717.h5",
    ),
    ({"primary_path": "/d/2022_T101.h5"}, "/d/2022_T101.h5"),
]


@pytest.mark.parametrize("dataset_type", ["kspace", "image", "nifti", None])
def test_records_not_named_as_m4raw_keep_their_keys(dataset_type) -> None:
    records = [r for r, _ in _OTHER_RECORDS]
    stamped = with_declared_subjects(records, dataset_type)
    assert stamped == records and stamped[0] is not records[0]
    assert [record_split_key(r) for r in stamped] == [k for _, k in _OTHER_RECORDS]


def test_a_mixed_index_keys_each_record_on_its_own() -> None:
    records = [
        {"primary_path": "/d/2022061001_T101.h5"},
        {"primary_path": "/d/file1000000.h5"},
        {"primary_path": "/d/2022061001_FLAIR01.h5"},
        {"primary_path": "/d/sub-03/anat/sub-03_T1w.nii.gz"},
    ]
    keys = [record_split_key(r) for r in with_declared_subjects(records, "kspace")]
    assert keys == ["2022061001", "/d/file1000000.h5", "2022061001", "sub-03"]


def test_precedence_is_subject_field_then_sub_label_then_m4raw_name() -> None:
    labelled = {"primary_path": "/d/sub-03/2022061001_T101.h5"}
    agree = {"primary_path": "/d/2022061001_T101.h5", "patient_id": "2022061001"}
    stamped = with_declared_subjects([labelled, agree], "kspace")
    assert stamped[0] == labelled and record_split_key(stamped[0]) == "sub-03"
    assert stamped[1]["subject_id"] == "2022061001"
    disagree = {"primary_path": "/d/sub-03/2022061001_T101.h5", "subject_id": "p7"}
    for dataset_type in ("kspace", "m4raw"):
        with pytest.raises(ValueError, match="declares subject_id='p7'"):
            with_declared_subjects([disagree], dataset_type)


@pytest.mark.parametrize("name", ["2022061001", "2022061001_T1", "notes.h5", ""])
def test_the_declared_type_raises_on_an_m4raw_name_that_does_not_parse(name: str) -> None:
    with pytest.raises(ValueError, match="M4Raw file"):
        with_declared_subjects([{"primary_path": f"/d/{name}"}], "m4raw")
    assert with_declared_subjects([{"primary_path": f"/d/{name}"}], "kspace")[0].keys() == {
        "primary_path"
    }


def test_the_declared_type_reads_the_path_and_refuses_a_disagreeing_subject() -> None:
    (stamped,) = with_declared_subjects([{"relative_path": "a/2022061001_FLAIR02.h5"}], "m4raw")
    assert stamped["subject_id"] == "2022061001"
    agree = {"primary_path": "/d/2022061001_T101.h5", "patient_id": "2022061001"}
    assert with_declared_subjects([agree], "m4raw")[0]["subject_id"] == "2022061001"


#: The shape build_cross_site_manifest.py wrote: the file's own id copied into ``subject_id``.
_SELF_DECLARED = {"file_id": "2022061003_T101", "subject_id": "2022061003_T101"}


@pytest.mark.parametrize("dataset_type", ["m4raw", "kspace", "image"])
def test_a_subject_equal_to_the_file_id_is_no_declaration(dataset_type) -> None:
    (stamped,) = with_declared_subjects([_SELF_DECLARED], dataset_type)
    assert stamped["subject_id"] == "2022061003"
    other = {**_SELF_DECLARED, "subject_id": "2022061004_T101"}
    with pytest.raises(ValueError, match="2022061004_T101"):
        with_declared_subjects([other], dataset_type)


def test_the_refusal_names_the_field_the_manifest_and_the_remedy() -> None:
    record = {"primary_path": "/d/2022061001_T101.h5", "patient_id": "p7"}
    with pytest.raises(DeclaredSubjectError) as exc:
        with_declared_subjects([record], "kspace", source="data/manifests/m4raw_train.json")
    assert str(exc.value) == (
        "data/manifests/m4raw_train.json: record '/d/2022061001_T101.h5' declares "
        "patient_id='p7' but its file name names patient '2022061001'; set patient_id to "
        "'2022061001' or delete it so the name decides."
    )


@pytest.mark.parametrize(
    ("dataset_type", "naming"),
    [("m4raw", "m4raw"), ("m4raw_multicoil", "release"), ("kspace", "release"), (None, "release")],
)
def test_naming_for_gives_the_crate_rule_of_each_type(dataset_type, naming) -> None:
    assert naming_for(dataset_type) == naming


def test_every_naming_rule_the_table_names_is_one_the_crate_accepts() -> None:
    from spectramr_io import split_records

    for rule in {"release", *NAMING_BY_DATASET_TYPE.values()}:
        names = ["d/2022061001_T101.h5", "d/2022061002_T101.h5"]
        cols = {"subject_id": ["2022061001", "2022061002"], "relative_path": names}
        split_records(cols, random_strategy(0.5), 0, naming=rule)


def test_an_unparsed_m4raw_name_is_refused_naming_its_manifest() -> None:
    with pytest.raises(ValueError, match=r"^m4raw_val\.json: M4Raw file 'scan'"):
        with_declared_subjects([{"file_id": "scan"}], "m4raw", source="m4raw_val.json")


def test_the_stamp_still_decides_the_split_key_and_the_records_digest() -> None:
    """The crate keys an unstamped release name on its patient, but writes the file into
    ``record_split_key`` and ``records_digest``; dropping the stamp would move both."""
    record = {"relative_path": "2022061001_T101.h5", "file_id": "2022061001_T101"}
    (stamped,) = with_declared_subjects([record], "m4raw")
    assert record_split_identity(record) == ("2022061001", "m4raw_name")
    assert record_split_identity(stamped) == ("2022061001", "subject_field")
    assert (record_split_key(record), record_split_key(stamped)) == (
        "2022061001_T101.h5",
        "2022061001",
    )
    assert records_digest([record]) != records_digest([stamped])


def test_without_the_stamp_a_non_release_contrast_leaks_through_the_guard() -> None:
    """``guard_splits`` takes no ``naming``, so only the stamp reads the patient of a PD file."""
    raw = {side: [{"file_id": f"2022061001_PD0{n}"}] for side, n in (("train", 1), ("val", 2))}
    assert_disjoint_subjects(raw, dataset="m4raw")
    stamped = {side: with_declared_subjects(r, "m4raw") for side, r in raw.items()}
    with pytest.raises(SplitLeakError, match="2022061001"):
        assert_disjoint_subjects(stamped, dataset="m4raw")
