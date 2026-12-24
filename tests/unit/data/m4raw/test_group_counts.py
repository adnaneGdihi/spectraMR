"""``M4RawGroupCounts.provenance_counts``: files, groups, patients and contrasts of a split,
counted in the units a user checks and from the in-memory records alone."""

from __future__ import annotations

from typing import Any

from spectramr.data.m4raw.group_counts import M4RawGroupCounts


class _Split(M4RawGroupCounts):
    def __init__(self, groups: list[dict[str, Any]], slice_level_records: bool = False) -> None:
        self._groups = groups
        self.slice_level_records = slice_level_records


def test_files_on_disk_and_groups_in_the_index_are_different_counts() -> None:
    counts = _Split(
        [{"paths": ["/d/p1_T101.h5", "/d/p1_T102.h5"], "patient_id": "p1", "contrast": "T1"}]
    ).provenance_counts()
    assert counts["files"] == 2
    assert counts["groups"] == 1
    assert counts["patients"] == 1
    assert counts["per_contrast"] == {"T1": 1}


def test_a_federated_pair_counts_both_halves_and_a_shared_path_once() -> None:
    counts = _Split(
        [
            {
                "source": ["/d/p1_T1.h5", "/d/shared.h5"],
                "target": ["/d/p1_T2.h5", "/d/shared.h5"],
                "patient_id": "p1",
                "target_contrast": "T2",
            }
        ]
    ).provenance_counts()
    assert counts["files"] == 3, "4 references, one shared path"
    assert counts["groups"] == 1 and counts["patients"] == 1
    assert counts["per_contrast"] == {"T2": 1}, "federated records key off target_contrast"


def test_patients_is_not_the_group_count() -> None:
    counts = _Split(
        [
            {"paths": ["/d/a_T1.h5"], "patient_id": "p1", "contrast": "T1"},
            {"paths": ["/d/a_T2.h5"], "patient_id": "p1", "contrast": "T2"},
            {"paths": ["/d/b_T1.h5"], "patient_id": "p2", "contrast": "T1"},
        ]
    ).provenance_counts()
    assert counts["groups"] == 3
    assert counts["patients"] == 2
    assert counts["per_contrast"] == {"T1": 2, "T2": 1}, "groups per contrast, not files"


def test_files_per_contrast_exposes_the_repetition_asymmetry() -> None:
    counts = _Split(
        [
            {
                "paths": ["/d/p1_T101.h5", "/d/p1_T102.h5", "/d/p1_T103.h5"],
                "patient_id": "p1",
                "contrast": "T1",
            },
            {
                "paths": ["/d/p1_T201.h5", "/d/p1_T202.h5", "/d/p1_T203.h5"],
                "patient_id": "p1",
                "contrast": "T2",
            },
            {
                "paths": ["/d/p1_FLAIR01.h5", "/d/p1_FLAIR02.h5"],
                "patient_id": "p1",
                "contrast": "FLAIR",
            },
        ]
    ).provenance_counts()
    assert counts["per_contrast"] == {"FLAIR": 1, "T1": 1, "T2": 1}
    assert counts["files_per_contrast"] == {"FLAIR": 2, "T1": 3, "T2": 3}
    assert counts["files"] == 8
    assert sum(counts["files_per_contrast"].values()) == counts["files"]


def test_files_per_contrast_counts_a_shared_federated_source_once_under_its_own_contrast() -> None:
    t1 = ["/d/p1_T101.h5", "/d/p1_T102.h5"]
    counts = _Split(
        [
            {
                "source": list(t1),
                "target": ["/d/p1_T201.h5", "/d/p1_T202.h5"],
                "patient_id": "p1",
                "target_contrast": "T2",
                "source_contrast": "T1",
            },
            {
                "source": list(t1),
                "target": ["/d/p1_FLAIR01.h5"],
                "patient_id": "p1",
                "target_contrast": "FLAIR",
                "source_contrast": "T1",
            },
        ]
    ).provenance_counts()
    assert counts["files_per_contrast"] == {"FLAIR": 1, "T1": 2, "T2": 2}
    assert counts["per_contrast"] == {"FLAIR": 1, "T2": 1}
    assert sum(counts["files_per_contrast"].values()) == counts["files"] == 5


def test_a_record_naming_no_contrast_is_left_out_and_the_shortfall_reports_it() -> None:
    counts = _Split(
        [
            {"paths": ["/d/p1_T101.h5"], "patient_id": "p1", "contrast": "T1"},
            {"paths": ["/d/p2_mystery.h5"], "patient_id": "p2"},
        ]
    ).provenance_counts()
    assert counts["files_per_contrast"] == {"T1": 1}
    assert counts["files"] == 2
    assert sum(counts["files_per_contrast"].values()) < counts["files"]


def test_slice_records_are_counted_apart_from_their_groups() -> None:
    def records(group: int, n: int) -> list[dict[str, Any]]:
        return [
            {
                "paths": [f"/d/p{group}_T101.h5", f"/d/p{group}_T102.h5"],
                "patient_id": f"p{group}",
                "contrast": "T1",
                "group_index": group,
            }
            for _ in range(n)
        ]

    sliced = _Split(records(0, 3) + records(1, 2), slice_level_records=True).provenance_counts()
    assert sliced == {
        "groups": 2,
        "patients": 2,
        "files": 4,
        "per_contrast": {"T1": 2},
        "files_per_contrast": {"T1": 4},
        "slice_records": 5,
    }
    assert "slice_records" not in _Split(records(0, 1) + records(1, 1)).provenance_counts()
