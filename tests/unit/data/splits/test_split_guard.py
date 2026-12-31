"""The split guard (SPEC-LIFECYCLE-001 I10): declarations, acceptance and planted leaks.

Every plant is a literal record list, one per leak shape the guard claims to refuse
(rule 15): (a) a shared ``subject_id``, (b) a shared ``sub-*`` label only in the path,
(c) a shared file with no subject, (d) a self-indexed dataset with no ``split_records()``,
(g) a record with no identity, (h) a shared file whose two sides resolve to different
identity sources, (i) one M4Raw patient's release-named files on both sides, (j) a blank subject
field that would otherwise merge every blank record into one identity.
(e) the role split lives in ``test_data_pipeline_director_split_guard.py`` because the
guard's signature takes no role. ``SplitRole`` is tested in ``test_enums.py``. (f) the digest is a characterization against literals
computed from ``test_split_record._records_digest`` before it moved here. The identity, the
refusals and the digest are ``spectramr_io``'s; these tests pin them through the Python seam.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_type_hints

import pytest

from spectramr.core.seeding import SeedPlan
from spectramr.data.index.preprocessed_artifacts import PreprocessedSample
from spectramr.data.index.recorded_subjects import synthetic_records
from spectramr.data.splits.split_guard import (
    IdentitySource,
    SplitHashEntry,
    SplitHashes,
    SplitIdentityError,
    SplitLeakError,
    assert_disjoint_subjects,
    records_digest,
    split_records_of,
)
from spectramr.data.splits.split_utils import record_split_identity

pytestmark = pytest.mark.unit

# --- declarations (green) ---------------------------------------------------------------


def test_split_hash_entry_declares_the_four_stamped_fields() -> None:
    hints = get_type_hints(SplitHashEntry)
    assert set(hints) == {"records_sha256", "n_records", "n_identities", "identity_source"}
    assert hints["records_sha256"] is str and hints["n_records"] is int
    assert get_args(SplitHashes) == (str, SplitHashEntry)


def test_identity_sources_are_the_resolver_ones_plus_synthetic() -> None:
    """The stamped vocabulary is the one ``record_split_identity`` emits; ``synthetic`` is declared."""
    emitted = {
        record_split_identity({"subject_id": "s1"})[1],
        record_split_identity("/d/sub-01_T1w.nii.gz")[1],
        record_split_identity("/d/2022061001_T101.h5")[1],
        record_split_identity("/d/file1000001.h5")[1],
    }
    assert set(get_args(IdentitySource)) == emitted | {"synthetic"}


def test_the_identity_source_rank_is_the_crates() -> None:
    import spectramr_io

    from spectramr.data.splits.split_guard import SOURCE_RANK

    assert dict(spectramr_io.SPLIT_SOURCE_RANK) == SOURCE_RANK
    assert set(SOURCE_RANK) == set(get_args(IdentitySource))


def test_the_guard_is_the_crates_and_the_python_checker_is_gone(monkeypatch) -> None:
    """One owner (rule 17): ``assert_disjoint_subjects`` is a call to ``guard_splits``."""
    import spectramr_io

    from spectramr.data.splits import split_guard

    assert SplitLeakError is spectramr_io.SplitLeakError
    assert SplitIdentityError is spectramr_io.SplitIdentityError
    assert records_digest is spectramr_io.records_digest
    for retired in ("_resolve", "_identity", "_file_key", "_refuse_overlap"):
        assert not hasattr(split_guard, retired), retired
    calls = []

    class _Spy:
        def guard_splits(self, splits, dataset):
            calls.append((sorted(splits), dataset))
            return spectramr_io.guard_splits(splits, dataset)

    monkeypatch.setattr(split_guard, "_IO", _Spy())
    assert_disjoint_subjects({"train": _TRAIN, "val": _VAL}, dataset="d")
    assert calls == [(["train", "val"], "d")]


def test_split_leak_error_is_a_value_error() -> None:
    assert issubclass(SplitLeakError, ValueError)


# --- (f) digest: characterization, byte-identical to the pre-move function (green) --------

_DIGEST_FIXTURE = [
    {"subject_id": "P07", "relative_path": "site_a/P07/scan.h5"},  # relative_path kept whole
    {"primary_path": "/data/x/sub-03_T1w.nii.gz"},  # sub-* label from the file name
    {"path": "/data/y/file1000123.h5"},  # file identity
    {"file_id": "vol_9"},
    "/raw/sub-11/anat/sub-11_T2w.nii.gz",  # bare path with a label
    "/raw/m4raw/2022_T101.h5",  # bare path without one
    {"patient_id": "pt-2"},  # subject and no file key: file name ""
]


def test_digest_matches_the_pre_guard_literal() -> None:
    assert records_digest(_DIGEST_FIXTURE) == (
        "6b665dfe7690a6f9247b68aa8c8cb28e00c7bf2327af271c23678fe53afbb48c"
    )
    assert records_digest(list(reversed(_DIGEST_FIXTURE))) == records_digest(_DIGEST_FIXTURE)
    assert records_digest([]) == (
        "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    )


def test_test_split_record_reads_the_guard_digest() -> None:
    """One digest owner: the test-split record no longer carries its own copy."""
    from spectramr.data.index import test_split_record

    assert test_split_record.records_digest is records_digest
    assert not hasattr(test_split_record, "_records_digest")


# --- the guard: acceptance and plants (red) -----------------------------------------------

_TRAIN = [
    {"subject_id": "s1", "relative_path": "s1/a.h5", "file_id": "s1a"},
    {"subject_id": "s2", "relative_path": "s2/a.h5", "file_id": "s2a"},
]
_VAL = [{"subject_id": "s3", "relative_path": "s3/a.h5", "file_id": "s3a"}]


def test_disjoint_splits_are_stamped() -> None:
    hashes = assert_disjoint_subjects({"train": _TRAIN, "val": _VAL}, dataset="d")
    assert set(hashes) == {"train", "val"}
    assert hashes["train"] == {
        "records_sha256": records_digest(_TRAIN),
        "n_records": 2,
        "n_identities": 2,
        "identity_source": "subject_field",
    }
    assert hashes["val"]["n_identities"] == 1


def test_a_single_served_split_is_hashed_without_comparison() -> None:
    """The evaluation role's call: only the served side, no partner to leak into."""
    hashes = assert_disjoint_subjects({"val": _TRAIN}, dataset="d")
    assert list(hashes) == ["val"] and hashes["val"]["n_records"] == 2


def test_train_equal_to_val_is_refused() -> None:
    with pytest.raises(SplitLeakError, match=r"train.*val|val.*train"):
        assert_disjoint_subjects({"train": _TRAIN, "val": _TRAIN}, dataset="d")


_PLANTS = {
    # (a) one subject, two different files, one per split.
    "a_shared_subject_field": (
        [{"subject_id": "s1", "relative_path": "s1/run1.h5", "file_id": "r1"}],
        [{"subject_id": "s1", "relative_path": "s1/run2.h5", "file_id": "r2"}],
        "s1",
        "subject_field",
    ),
    # (b) no subject field; the BIDS label sits only in the two (different) paths.
    "b_shared_sub_label_in_path": (
        [{"path": "/d/sub-07/anat/sub-07_T1w.nii.gz", "file_id": "sub-07_T1w"}],
        [{"path": "/d/sub-07/anat/sub-07_T2w.nii.gz", "file_id": "sub-07_T2w"}],
        "sub-07",
        "subject_label",
    ),
    # (c) no subject at all; the same file is listed in both splits.
    "c_shared_file_no_subject": (
        [{"relative_path": "knee/file1000001.h5", "file_id": "k1"}],
        [{"relative_path": "knee/file1000001.h5", "file_id": "k1"}],
        "knee/file1000001.h5",
        "file",
    ),
}


@pytest.mark.parametrize("shape", sorted(_PLANTS))
def test_planted_leak_is_refused(shape: str) -> None:
    train, val, leaked, source = _PLANTS[shape]
    with pytest.raises(SplitLeakError) as err:
        assert_disjoint_subjects({"train": train, "val": val}, dataset="d")
    message = str(err.value)
    assert leaked in message and source in message
    assert "train" in message and "val" in message


def test_the_message_lists_at_most_twenty_ids() -> None:
    shared = [{"subject_id": f"s{i:02d}", "file_id": f"f{i:02d}"} for i in range(30)]
    with pytest.raises(SplitLeakError) as err:
        assert_disjoint_subjects({"train": shared, "val": shared}, dataset="d")
    assert sum(f"s{i:02d}" in str(err.value) for i in range(30)) == 20


def test_planted_d_a_dataset_without_split_records_is_refused() -> None:
    class _SelfIndexedWithoutRecords:
        def __init__(self) -> None:
            self.index = [{"subject_id": "s1"}]

    with pytest.raises(TypeError, match="split_records"):
        split_records_of(_SelfIndexedWithoutRecords())


# --- (d) census: every registry self-indexed type names its records -----------------------

_SUBJ = [
    {"subject_id": "s1", "path": "/d/s1/a.h5", "file_id": "a1"},
    {"subject_id": "s2", "path": "/d/s2/a.h5", "file_id": "a2"},
]
#: ``BartKspaceDataset._build_index_record`` output: a basename and a header-only shape.
_BART = [
    {"path": "/d/cfl/scan01", "shape": [1, 8, 8], "file_id": "scan01"},
    {"path": "/d/cfl/scan02", "shape": [1, 8, 8], "file_id": "scan02"},
]
_RECORDED = "spectramr.data.index.recorded_subjects.RecordedSubjectsDataset"
_PREPROCESSED = [
    PreprocessedSample(
        subject_id=s, input_path=Path(f"/p/{s}/in.npy"), target_path=Path(f"/p/{s}/t.npy")
    )
    for s in ("s1", "s2")
]

#: type -> [(class, attributes a bare instance needs to list its records)], each in the shape
#: its index builder emits: ``index``, ``_samples``, ``files``, ``records`` ((subject, i)
#: tuples); fmri/oracle_bssfp/field_ref key their file as ``volume``/``stack``/``target``,
#: which ``record_split_identity`` does not read. The generators build ``RecordedSubjectsDataset``.
_RECORDS_HELD_IN: dict[str, list[tuple[str, dict]]] = {
    "bart_kspace": [("spectramr.data.plane.datasets.bart.BartKspaceDataset", {"index": _BART})],
    "bids_paired": [
        ("spectramr.data.plane.datasets.bids_paired.BidsPairedDataset", {"index": _SUBJ})
    ],
    "cine": [("spectramr.data.plane.datasets.cine.CineMRIDataset", {"index": _SUBJ})],
    "field_ref": [
        (
            "spectramr.data.plane.datasets.field_ref.FieldRefDataset",
            {"index": [{"target": "/d/sub-01_T1w.nii.gz", "b0_map": None, "b1_map": None}]},
        )
    ],
    "flow_synthetic": [
        (
            "spectramr.data.plane.datasets.flow_synthetic.FlowSyntheticDataset",
            {
                "n_subjects": 2,
                "split": "train",
                "plan": SeedPlan(master=0),
                "block": SimpleNamespace(grid=(3, 8, 8)),
            },
        )
    ],
    "fmri": [
        (
            "spectramr.data.plane.datasets.fmri_bold_series.FMRIBoldSeriesDataset",
            {"index": [{"volume": "/d/sub-01_bold.nii.gz"}, {"volume": "/d/sub-02_bold.nii.gz"}]},
        )
    ],
    "ismrmrd_kspace": [
        (
            "spectramr.data.plane.datasets.ismrmrd.IsmrmrdKspaceDataset",
            {"index": ["/d/meas_01.h5", "/d/meas_02.h5"]},
        )
    ],
    "m4raw_triplet": [
        (
            "spectramr.data.plane.datasets.m4raw_triplet.M4RawTripletDataset",
            {"records": [("2022_T101", 0), ("2022_T101", 1)]},
        ),
        (
            "spectramr.data.plane.datasets.m4raw_repetition_triplet.M4RawRepetitionTripletDataset",
            {"records": [("2022_T101", 0), ("2022_T101", 1)]},
        ),
    ],
    "noncartesian_samples": [
        (
            "spectramr.data.plane.datasets.noncartesian.NonCartesianSamplesDataset",
            {"records": _SUBJ},
        )
    ],
    "scanner_twin": [
        (
            f"spectramr.data.plane.datasets.scanner_twin.ScannerTwin{kind}Dataset",
            {
                count: 2,
                "split": split,
                "plan": SeedPlan(master=0),
                "scanner": SimpleNamespace(classes=["brain/healthy"]),
            },
        )
        for kind, split, count in (("Train", "train", "train_patients"), ("Fixed", "probe", "patients"))
    ],
    "solver_items": [
        (
            "spectramr.data.plane.datasets.solver_items.SolverItemsDataset",
            {"records": _SUBJ},
        )
    ],
    "npy_slice": [
        (
            "spectramr.data.plane.datasets.slice_npy.SliceDataset",
            {"files": ["/d/sub-01_s003.npy", "/d/sub-01_s004.npy"]},
        )
    ],
    "oracle_bssfp": [
        (
            "spectramr.data.plane.datasets.oracle_bssfp.OracleBssfpDataset",
            {"index": [{"stack": "/d/s1_bssfp.npy", "b0_map": "/d/s1_b0.npy"}]},
        )
    ],
    "pde_synthetic": [(_RECORDED, {"_split_records": synthetic_records([0, 1], "burgers_1d")})],
    "png_paired": [
        ("spectramr.data.plane.datasets.png_paired.PngPairedDataset", {"index": _SUBJ})
    ],
    "preprocessed": [
        (
            "spectramr.data.plane.datasets.preprocessed.PreprocessedMRIDataset",
            {"_samples": _PREPROCESSED},
        )
    ],
    "quantitative": [
        ("spectramr.data.plane.datasets.quantitative.QuantitativeMapDataset", {"index": _SUBJ})
    ],
    "synthetic": [(_RECORDED, {"_split_records": synthetic_records([0, 1], "synthetic")})],
}
_CASES = [(t, path, attrs) for t, rows in sorted(_RECORDS_HELD_IN.items()) for path, attrs in rows]


def _self_indexed() -> frozenset[str]:
    from spectramr.data.builders.dataset_instantiator import self_indexed_dataset_types

    return self_indexed_dataset_types()


def _bare(dotted: str, attrs: dict):
    module, _, name = dotted.rpartition(".")
    obj = object.__new__(getattr(importlib.import_module(module), name))
    for key, value in attrs.items():
        object.__setattr__(obj, key, value)
    return obj


def test_the_census_covers_every_registry_self_indexed_type() -> None:
    """A new self-indexed type fails here until it has a row, so it cannot dodge the guard."""
    types = _self_indexed()
    assert types, "the registry yielded no self-indexed type; the census would be vacuous"
    assert set(_RECORDS_HELD_IN) == set(types)


@pytest.mark.parametrize(
    ("dataset_type", "cls", "attrs"),
    _CASES,
    ids=[f"{t}:{p.rsplit('.', 1)[1]}" for t, p, _ in _CASES],
)
def test_every_self_indexed_class_names_its_records(
    dataset_type: str, cls: str, attrs: dict
) -> None:
    records = split_records_of(_bare(cls, attrs))
    assert records and all(isinstance(r, Mapping) for r in records)
    for record in records:
        assert "synthetic_seed" in record or record_split_identity(record) is not None, dataset_type
        assert record.get("file_id"), dataset_type
    if dataset_type == "m4raw_triplet":
        assert {record_split_identity(r) for r in records} == {("2022_t101", "subject_field")}


# --- (g) identity-less records, (h) mixed sources, roles ---------------------------------


def test_planted_g_a_record_with_no_identity_is_refused_not_digested_by_address() -> None:
    """``record_split_key`` would key it on ``id(record)``: a digest that changes every run."""
    with pytest.raises(SplitIdentityError, match=r"'val' record 1 .*'scan_id': 'x9'"):
        assert_disjoint_subjects({"train": _TRAIN, "val": [_VAL[0], {"scan_id": "x9"}]}, dataset="d")


def test_planted_h_a_shared_file_is_refused_when_the_sides_resolve_differently() -> None:
    """Train keys on its subject field, val on the file: the identities alone never collide."""
    train = [{"subject_id": "s1", "relative_path": "knee/file1000001.h5", "file_id": "k1"}]
    val = [{"relative_path": "knee/file1000001.h5", "file_id": "k1"}]
    with pytest.raises(SplitLeakError, match=r"key: file.*knee/file1000001\.h5"):
        assert_disjoint_subjects({"train": train, "val": val}, dataset="d")


def test_planted_i_one_m4raw_patient_on_both_sides_is_refused() -> None:
    """Unstamped release names (#4750): the retired Python key was the file, so two
    contrasts of patient 2022061001 passed as two subjects."""
    train = [{"relative_path": "2022061001_T101.h5", "file_id": "2022061001_T101"}]
    val = [{"relative_path": "2022061001_FLAIR01.h5", "file_id": "2022061001_FLAIR01"}]
    with pytest.raises(SplitLeakError, match=r"key: m4raw_name.*'2022061001'"):
        assert_disjoint_subjects({"train": train, "val": val}, dataset="m4raw")


def test_planted_j_blank_subjects_are_keyed_on_their_files() -> None:
    """A subject blank once stripped is no subject (#5135): the retired key merged every
    blank record into the identity ``""`` and refused disjoint files as one subject."""
    train = [{"subject_id": " ", "relative_path": "a.h5", "file_id": "a"}]
    val = [{"subject_id": "  ", "relative_path": "b.h5", "file_id": "b"}]
    hashes = assert_disjoint_subjects({"train": train, "val": val}, dataset="d")
    assert hashes["train"]["identity_source"] == "file"


def test_a_split_is_stamped_with_its_weakest_identity_source() -> None:
    mixed = [
        {"subject_id": "s1", "file_id": "m1"},
        {"path": "/d/sub-02_T1w.nii.gz", "file_id": "m2"},
        {"path": "/d/scan9.h5", "file_id": "m3"},
    ]
    hashes = assert_disjoint_subjects({"train": mixed, "val": []}, dataset="d")
    assert hashes["train"]["identity_source"] == "file"
    assert hashes["val"] == {
        "records_sha256": records_digest([]),
        "n_records": 0,
        "n_identities": 0,
        "identity_source": "file",
    }


def test_synthetic_seeds_are_the_identity_and_digest_deterministically() -> None:
    train, val = synthetic_records([0, 1], "synthetic"), synthetic_records([0], "synthetic")
    with pytest.raises(SplitLeakError, match=r"key: synthetic.*synthetic-0"):
        assert_disjoint_subjects({"train": train, "val": val}, dataset="d")
    hashes = assert_disjoint_subjects({"train": train, "val": synthetic_records([2], "synthetic")}, dataset="d")
    assert hashes["train"]["identity_source"] == "synthetic"
    assert hashes["train"]["records_sha256"] == records_digest(synthetic_records([0, 1], "synthetic"))


def test_the_role_decides_whether_train_and_val_are_compared() -> None:
    from spectramr.config.schemas.enums import SplitRole
    from spectramr.data.splits.split_guard import guard_loader_split

    assert list(guard_loader_split(SplitRole.EVALUATION, _TRAIN, _TRAIN, dataset="d")) == ["val"]
    with pytest.raises(SplitLeakError):
        guard_loader_split(SplitRole.TRAINING, _TRAIN, _TRAIN, dataset="d")
    with pytest.raises(ValueError, match="testing"):
        guard_loader_split("testing", _TRAIN, _VAL, dataset="d")


def test_a_multi_domain_build_compares_the_union_of_domain_trains() -> None:
    """(e) The parent's own train is never served; the domains' union is, and it leaks here."""
    from spectramr.config.schemas.enums import SplitRole
    from spectramr.data.splits.split_guard import guard_loader_split

    with pytest.raises(SplitLeakError, match="s3"):
        guard_loader_split(SplitRole.TRAINING, _TRAIN, _VAL, domain_train=[*_TRAIN, *_VAL], dataset="d")
    hashes = guard_loader_split(SplitRole.TRAINING, _VAL, _VAL, domain_train=_TRAIN, dataset="d")
    assert hashes["train"]["n_records"] == 2


# --- a volume without file_id is refused, naming the dataset and the record (2026-11-29) -----


@pytest.mark.parametrize(
    "record",
    [{"subject_id": "s9", "relative_path": "s9/a.h5"}, {"path": "/d/sub-01_T1w.nii.gz"}, "/d/x.h5"],
    ids=["subject_and_path", "path_only", "bare_path"],
)
def test_a_volume_without_file_id_is_refused_naming_the_dataset(record) -> None:
    from spectramr.data.file_identity import MissingFileIdError

    with pytest.raises(MissingFileIdError, match=r"dataset 'fastmri'.*no file_id") as err:
        assert_disjoint_subjects({"train": _TRAIN, "val": [record]}, dataset="fastmri")
    assert "a.h5" in str(err.value) or "x.h5" in str(err.value) or "sub-01" in str(err.value)


def test_test_site_records_are_compared_with_train_and_val() -> None:
    """H5: records ``data.split.test_sites`` dropped join the comparison when present."""
    from spectramr.config.schemas.enums import SplitRole
    from spectramr.data.splits.split_guard import guard_loader_split

    test = [{"subject_id": "s9", "relative_path": "s9/a.h5", "file_id": "s9a"}]
    hashes = guard_loader_split(SplitRole.TRAINING, _TRAIN, _VAL, dataset="d", test=test)
    assert set(hashes) == {"train", "val", "test"}
    assert set(guard_loader_split(SplitRole.TRAINING, _TRAIN, _VAL, dataset="d")) == {"train", "val"}
    with pytest.raises(SplitLeakError, match=r"'train' and 'test'.*s1"):
        guard_loader_split(SplitRole.TRAINING, _TRAIN, _VAL, dataset="d", test=[dict(_TRAIN[0])])
    assert list(guard_loader_split(SplitRole.EVALUATION, _TRAIN, _VAL, dataset="d", test=test)) == ["val"]
