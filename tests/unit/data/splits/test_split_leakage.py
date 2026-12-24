"""The split-leakage analyzer (data SSOT): the audit half of ``check_train_val_split_leakage``.

``analyze_split_leakage`` replays the loader's own split (``ManifestLoader.load_index`` with the
run's partition seed) and reports a subject or file on two sides. Two independently authored
manifests (``validation_index_path``) are the real leak surface; a split the crate draws is
subject-grouped. A manifest the loader refuses is reported refused with the loader's reason; one
absent from this host is skipped, since manifests are gitignored and present only with the data.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import spectramr_io as io

from spectramr.data.splits.split_leakage import (
    analyze_calibration_split_leakage,
    analyze_split_leakage,
    analyze_test_split_leakage,
    crate_leak,
)
from spectramr.data.splits.split_leakage_core import _overlap_report
from spectramr.data.splits.split_leakage_partition import partition_leakage_report
from spectramr.data.splits.split_utils import FILE_KEYS
from tests.utils.data_config_stub import DataConfigStub

pytestmark = pytest.mark.unit


def _v1(path: Path, subjects: list[str], per_subject: int = 1) -> str:
    """A crate-written manifest v1 at ``path`` listing ``per_subject`` files per subject."""
    data = path.with_suffix("")
    for s in subjects:
        (data / s).mkdir(parents=True, exist_ok=True)
        for k in range(per_subject):
            np.save(data / s / f"{s}_T1w_{k}.npy", np.zeros((2, 2), np.float32))
    io.manifest_build(str(data), "npy_slices", out=str(path))
    return str(path)


def _cfg(**kw: Any) -> Any:
    kw.setdefault("dataset_type", "kspace")
    kw.setdefault("validation_index_path", None)
    return SimpleNamespace(data=DataConfigStub(**kw))


# --------------------------------------------------------------------------- #
# the replayed train/validation split
# --------------------------------------------------------------------------- #


def test_two_manifests_sharing_a_subject_are_a_leak(tmp_path: Path) -> None:
    """The planted violation: sub-02 is in both independently authored files."""
    cfg = _cfg(
        index_path=_v1(tmp_path / "train.json", ["sub-01", "sub-02"]),
        validation_index_path=_v1(tmp_path / "val.json", ["sub-02", "sub-03"]),
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "leak" and rep.mode == "manifest_files"
    assert rep.key_kind == "subject" and rep.overlap == ("sub-02",)


def _sited(root: Path, rows: list[tuple[str, str]]) -> str:
    from tests.unit.data._site_records import write_manifest

    return str(write_manifest(root, [{"path": f"{s}_{site}.h5", "subject_id": s, "site": site} for s, site in rows]))


def test_a_crate_overlap_refusal_on_a_capped_two_manifest_route_is_a_leak(tmp_path: Path) -> None:
    """Planted: x9 is scanned at the declared test site and in training, so the crate refuses the
    test-site holdout. That refusal is the leak, named, not a skipped audit."""
    cfg = _cfg(
        index_path=_sited(tmp_path / "t", [("a0", "hosp_a"), ("a1", "hosp_a"), ("x9", "hosp_a")]),
        validation_index_path=_sited(tmp_path / "v", [("x9", "hosp_c"), ("b0", "hosp_b")]),
    )
    cfg.data.split = cfg.data.split.model_copy(
        update={"test_sites": ["hosp_c"], "max_train_subjects": 2}
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "leak" and rep.key_kind == "subject" and rep.overlap == ("x9",)
    assert rep.detail.startswith("the crate refuses the split")


def test_an_unreadable_manifest_stays_skipped_with_the_crate_reason(tmp_path: Path) -> None:
    cfg = _cfg(index_path=str(tmp_path / "gone.json"))
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "skipped" and "gone.json" in rep.detail


def test_crate_leak_reads_the_crate_message_and_nothing_else() -> None:
    with pytest.raises(ValueError) as refused:
        io.split_records(
            {"subject_id": ["a", "a", "b"]}, {"kind": "pre_split", "by": "indices", "val": [1], "test": []}, 0
        )
    rep = crate_leak(refused.value)
    assert rep is not None and rep.overlap == ("a",) and rep.key_kind == "subject"
    assert crate_leak(ValueError("data.split.type 'x' has no spectramr_io strategy")) is None


def test_crate_leak_reads_the_file_level_refusal_as_a_leak() -> None:
    msg = (
        "2 file path(s) appear in more than one split (train and val), "
        "e.g. [\"a.npy\", \"b.npy\"]: that is data leakage"
    )
    rep = crate_leak(ValueError(msg))
    assert rep is not None and rep.status == "leak"
    assert rep.key_kind == "file" and rep.overlap == ("a.npy", "b.npy")


def test_two_disjoint_manifests_are_clean(tmp_path: Path) -> None:
    cfg = _cfg(
        index_path=_v1(tmp_path / "train.json", ["sub-01", "sub-02"]),
        validation_index_path=_v1(tmp_path / "val.json", ["sub-03"]),
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "clean" and (rep.n_train, rep.n_val) == (2, 1)


def test_a_random_split_keeps_a_multi_file_subject_on_one_side(tmp_path: Path) -> None:
    path = _v1(tmp_path / "pool.json", [f"sub-0{i}" for i in range(1, 7)], per_subject=3)
    cfg = _cfg(index_path=path, split_strategy="random", validation_split=0.3)
    rep = analyze_split_leakage(cfg, split_seed=4)
    assert rep.status == "clean" and rep.mode == "manifest"
    assert rep.n_train + rep.n_val == 18


def test_a_train_only_split_is_clean(tmp_path: Path) -> None:
    cfg = _cfg(
        index_path=_v1(tmp_path / "pool.json", ["sub-01", "sub-02"]),
        split_strategy="random",
        validation_split=0.0,
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "clean" and rep.n_val == 0


def test_a_split_the_crate_refuses_is_refused_not_raised(tmp_path: Path) -> None:
    """The run refuses this split at build, so the audit fails with the crate's reason."""
    cfg = _cfg(
        index_path=_v1(tmp_path / "pool.json", ["sub-01"]),
        split_strategy="random",
        validation_split=0.5,
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "refused" and rep.mode == "loader"
    assert "single group or record" in rep.detail


def test_an_absent_manifest_is_skipped_naming_the_knob(tmp_path: Path) -> None:
    rep = analyze_split_leakage(_cfg(index_path=str(tmp_path / "gone.json")), split_seed=0)
    assert rep.status == "skipped" and "data.source.index_path" in rep.detail


def test_an_old_manifest_is_refused_with_the_crate_reason(tmp_path: Path) -> None:
    """Present but not v1: the loader refuses it on every host, so this is no indeterminate skip."""
    old = tmp_path / "v3.json"
    old.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
    rep = analyze_split_leakage(_cfg(index_path=str(old)), split_seed=0)
    assert rep.status == "refused" and '"3.0"' in rep.detail


# --------------------------------------------------------------------------- #
# held-out test manifest vs the training pool
# --------------------------------------------------------------------------- #


def _held_out_cfg(train: str | None, val: str | None, test: str | None) -> Any:
    return SimpleNamespace(
        data=SimpleNamespace(
            dataset_type="nifti",
            source=SimpleNamespace(
                index_path=train, validation_index_path=val, test_index_path=test
            ),
        )
    )


def test_held_out_subject_in_training_pool_is_a_leak(tmp_path: Path) -> None:
    """The planted violation: sub-02 trains AND is reported on."""
    rep = analyze_test_split_leakage(
        _held_out_cfg(
            _v1(tmp_path / "train.json", ["sub-01", "sub-02"]),
            _v1(tmp_path / "val.json", ["sub-03"]),
            _v1(tmp_path / "test.json", ["sub-02", "sub-04"]),
        )
    )
    assert rep.status == "leak" and rep.mode == "held_out_test"
    assert rep.key_kind == "subject" and rep.overlap == ("sub-02",)
    assert "held-out test" in rep.detail


def test_held_out_subject_in_validation_is_also_a_leak(tmp_path: Path) -> None:
    """Validation selects the checkpoint, so it is part of the pool."""
    rep = analyze_test_split_leakage(
        _held_out_cfg(
            _v1(tmp_path / "train.json", ["sub-01"]),
            _v1(tmp_path / "val.json", ["sub-03"]),
            _v1(tmp_path / "test.json", ["sub-03"]),
        )
    )
    assert rep.status == "leak" and rep.overlap == ("sub-03",)


def test_held_out_disjoint_is_clean(tmp_path: Path) -> None:
    rep = analyze_test_split_leakage(
        _held_out_cfg(
            _v1(tmp_path / "train.json", ["sub-01", "sub-02"]),
            _v1(tmp_path / "val.json", ["sub-03"]),
            _v1(tmp_path / "test.json", ["sub-04"]),
        )
    )
    assert rep.status == "clean" and rep.n_train == 3 and rep.n_val == 1


def test_held_out_undeclared_is_skipped_with_the_reason() -> None:
    rep = analyze_test_split_leakage(_held_out_cfg("train.json", None, None))
    assert rep.status == "skipped" and "validation (checkpoint-selection) set" in rep.detail


def test_held_out_absent_manifest_is_skipped(tmp_path: Path) -> None:
    train = _v1(tmp_path / "train.json", ["sub-01"])
    rep = analyze_test_split_leakage(_held_out_cfg(train, None, str(tmp_path / "missing.json")))
    assert rep.status == "skipped" and "not present locally" in rep.detail


# --------------------------------------------------------------------------- #
# the pure partition comparison
# --------------------------------------------------------------------------- #


def _scan(subject: str, ses: str) -> dict:
    return {
        "subject_id": subject,
        "primary_path": f"/data/sub-{subject}/ses-{ses}/anat/input.nii.gz",
        "file_id": f"sub-{subject}_ses-{ses}",
    }


def test_partition_leakage_clean_when_subjects_are_disjoint():
    from spectramr.data.splits.split_leakage_partition import partition_leakage_report

    report = partition_leakage_report(
        [_scan("01", "01"), _scan("01", "02")],
        [_scan("02", "01"), _scan("02", "02")],
        [_scan("03", "01")],
    )
    assert report.status == "clean"


def test_partition_leakage_flags_subject_in_two_splits():
    from spectramr.data.splits.split_leakage_partition import partition_leakage_report

    report = partition_leakage_report(
        [_scan("01", "01"), _scan("02", "01")],
        [_scan("02", "02")],
        [_scan("03", "01")],
    )
    assert report.status == "leak"
    assert "02" in report.overlap


def test_partition_leakage_flags_repeat_scan_straddling_the_boundary():
    """ses-01 in train and ses-02 in validation are different files of one subject."""
    from spectramr.data.splits.split_leakage_partition import partition_leakage_report

    report = partition_leakage_report(
        [_scan("05", "01"), _scan("06", "01")],
        [_scan("05", "02")],
        [_scan("07", "01")],
    )
    assert report.status == "leak"
    assert report.key_kind == "subject"
    assert "05" in report.overlap


def test_partition_leakage_flags_test_overlapping_validation():
    from spectramr.data.splits.split_leakage_partition import partition_leakage_report

    report = partition_leakage_report(
        [_scan("01", "01")],
        [_scan("07", "01")],
        [_scan("07", "02")],
    )
    assert report.status == "leak"
    assert "held-out test" in report.detail
    assert "07" in report.overlap


# --------------------------------------------------------------------------- #
# subject identity is record_split_key's, not a raw-field lookup
# --------------------------------------------------------------------------- #
def test_leak_detected_via_bids_primary_path() -> None:
    """The split_hint route stamps no subject_id: the sub-* label is the only identity."""
    pool = [{"primary_path": "/d/sub-01/anat/sub-01_T1w.nii.gz"}]
    test = [{"primary_path": "/d/sub-01/anat/sub-01_T2w.nii.gz"}]
    rep = _overlap_report("held_out_test", pool, test)
    assert rep.status == "leak"
    assert rep.key_kind == "subject"
    assert rep.overlap == ("sub-01",)
    assert "record_split_key" in rep.detail


@pytest.mark.parametrize("key", ["subject_id", "patient_id", "subject"])
def test_leak_detected_via_subject_field(key: str) -> None:
    left = [{key: "S1", "file_id": "a.h5"}]
    right = [{key: "S1", "file_id": "b.h5"}]
    rep = _overlap_report("explicit_manifest", left, right)
    # The audit names the normalised identity, the crate's subject column form.
    assert rep.status == "leak" and rep.key_kind == "subject" and rep.overlap == ("s1",)


@pytest.mark.parametrize("key", FILE_KEYS)
def test_leak_detected_via_sub_label_in_any_file_key(key: str) -> None:
    left = [{key: "sub-07/anat/sub-07_T1w.nii.gz"}]
    right = [{key: "sub-07/anat/sub-07_FLAIR.nii.gz"}]
    rep = _overlap_report("explicit_manifest", left, right)
    assert rep.status == "leak" and rep.key_kind == "subject" and rep.overlap == ("sub-07",)


def test_leak_detected_across_shapes_subject_field_vs_path_label() -> None:
    """One manifest stamps subject_id, the other carries only the path label."""
    left = [{"subject_id": "sub-03", "primary_path": "x/a.nii.gz"}]
    right = [{"primary_path": "/d/sub-03/anat/sub-03_T2w.nii.gz"}]
    rep = _overlap_report("held_out_test", left, right)
    assert rep.status == "leak" and rep.overlap == ("sub-03",)


def test_unlabelled_file_collision_is_file_level() -> None:
    """No subject field, no sub-* label: the identity is the file itself."""
    left = [{"primary_path": "m4raw/2022_T101.h5"}]
    right = [{"primary_path": "m4raw/2022_T101.h5"}]
    rep = _overlap_report("explicit_manifest", left, right)
    assert rep.status == "leak" and rep.key_kind == "file"


def test_unidentifiable_record_is_reported_not_trusted() -> None:
    left = [{"subject_id": "s1"}]
    right = [{"subject_id": "s2"}, {"contrast": "T1w"}]
    rep = _overlap_report("explicit_manifest", left, right)
    assert rep.status == "skipped"
    assert "unidentifiable" in rep.detail


def test_unidentifiable_pair_is_not_masked_by_a_later_clean_pair() -> None:
    train = [{"subject_id": "s1"}, {"contrast": "T1w"}]
    val = [{"subject_id": "s2"}]
    test = [{"subject_id": "s3"}]
    assert partition_leakage_report(train, val, test).status == "skipped"


def test_partition_leak_via_path_label() -> None:
    train = [{"primary_path": "/d/sub-01/anat/sub-01_T1w.nii.gz"}]
    val = [{"primary_path": "/d/sub-01/anat/sub-01_T2w.nii.gz"}]
    assert partition_leakage_report(train, val, []).status == "leak"


def test_distinct_subjects_by_path_label_stay_clean() -> None:
    left = [{"primary_path": "/d/sub-01/anat/sub-01_T1w.nii.gz"}]
    right = [{"primary_path": "/d/sub-02/anat/sub-02_T1w.nii.gz"}]
    rep = _overlap_report("explicit_manifest", left, right)
    assert rep.status == "clean"


# --------------------------------------------------------------------------- #
# residual calibration manifest vs train, validation and test (Stage A, A3)
# --------------------------------------------------------------------------- #


def _calibration_cfg(
    tmp_path: Path, calibration: list[str], dataset_type: str = "nifti", **sides
) -> Any:
    paths = {}
    for key in ("index_path", "validation_index_path", "test_index_path"):
        subjects = sides.get(key, [f"sub-{key[:2]}"])
        paths[key] = _v1(tmp_path / f"{key}.json", subjects)
    cal = _v1(tmp_path / "cal.json", calibration)
    return SimpleNamespace(
        data=SimpleNamespace(
            dataset_type=dataset_type,
            source=SimpleNamespace(**paths, calibration_index_path=cal),
        )
    )


@pytest.mark.parametrize(
    ("side", "name"),
    [
        ("index_path", "train"),
        ("validation_index_path", "validation"),
        ("test_index_path", "held-out test"),
    ],
)
def test_a_calibration_subject_on_any_scored_side_is_a_leak(tmp_path: Path, side, name) -> None:
    """The planted violation: one calibration subject also sits in train, val or test."""
    rep = analyze_calibration_split_leakage(
        _calibration_cfg(tmp_path, ["sub-09", "sub-07"], **{side: ["sub-07"]})
    )
    assert rep.status == "leak" and rep.overlap == ("sub-07",)
    assert f"{name} and calibration" in rep.detail


def test_a_disjoint_calibration_set_is_clean(tmp_path: Path) -> None:
    rep = analyze_calibration_split_leakage(_calibration_cfg(tmp_path, ["sub-09"]))
    assert rep.status == "clean" and rep.n_val == 1 and "3 declared" in rep.detail


def test_an_undeclared_calibration_set_is_skipped() -> None:
    source = SimpleNamespace(index_path="t.json", calibration_index_path=None)
    rep = analyze_calibration_split_leakage(SimpleNamespace(data=SimpleNamespace(source=source)))
    assert rep.status == "skipped" and "calibration_index_path" in rep.detail


def test_a_mock_host_is_skipped_not_read() -> None:
    from unittest.mock import MagicMock

    assert analyze_calibration_split_leakage(MagicMock()).status == "skipped"


@pytest.mark.parametrize("split_strategy", ["manifest", "random"])
def test_a_pool_test_side_is_left_to_the_partition_check(split_strategy) -> None:
    """The hint test side and the seeded carve are both sides of the loader's own partition."""
    cfg = _cfg(index_path="pool.json", split_strategy=split_strategy, enable_test_split=True)
    rep = analyze_test_split_leakage(cfg)
    assert rep.status == "skipped"
    assert "side of the data.source.index_path partition" in rep.detail


# --------------------------------------------------------------------------- #
# M4Raw: the patient a file name declares decides the key, when the subject field is no declaration
# --------------------------------------------------------------------------- #


def _named(root: Path, name: str) -> str:
    """A manifest v1 holding the one file ``name``, whose subject_id is the file stem."""
    from spectramr.data.index.manifest_v1 import write_v1

    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.h5").touch()
    rows = [{"path": f"{name}.h5", "subject_id": name, "contrast": "T1"}]
    return str(write_v1("manifest_from_files", root, "brain_fastmri", rows, root / "m.json"))


def test_a_patient_on_both_sides_of_explicit_manifests_is_a_leak(tmp_path: Path) -> None:
    """Planted: one patient's FLAIR trains while its T1 validates; keyed on the file it was clean."""
    cfg = _cfg(
        index_path=_named(tmp_path / "t", "2022061001_FLAIR01"),
        validation_index_path=_named(tmp_path / "v", "2022061001_T101"),
    )
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "leak" and rep.key_kind == "subject" and rep.overlap == ("2022061001",)


def test_a_patient_in_the_pool_and_the_held_out_test_is_a_leak(tmp_path: Path) -> None:
    cfg = _held_out_cfg(
        _named(tmp_path / "t", "2022061001_FLAIR01"), None, _named(tmp_path / "s", "2022061001_T101")
    )
    cfg.data.dataset_type = "kspace"
    rep = analyze_test_split_leakage(cfg)
    assert rep.status == "leak" and rep.overlap == ("2022061001",)


def test_a_name_that_m4raw_cannot_parse_is_refused_not_skipped(tmp_path: Path) -> None:
    paths = [_named(tmp_path / "t", "2022061001_T101"), _named(tmp_path / "v", "scan")]
    cfg = _cfg(index_path=paths[0], validation_index_path=paths[1], dataset_type="m4raw")
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "refused" and rep.detail.startswith(
        f"data.source.validation_index_path={paths[1]!r} "
    )
    assert "'scan'" in rep.detail


def test_a_subject_field_the_file_name_contradicts_is_refused_on_the_crate_route(
    tmp_path: Path,
) -> None:
    """Planted: the crate splits this pool while reading and refuses 2022061001_T101 declaring
    patient 2022061009. That refusal is a failure, not an indeterminate skip."""
    from spectramr.data.index.manifest_v1 import write_v1

    names = {"2022061001_T101": "2022061009", "2022061002_T101": "2022061002"}
    rows = []
    for name, subject in names.items():
        (tmp_path / f"{name}.h5").touch()
        rows.append({"path": f"{name}.h5", "subject_id": subject, "contrast": "T1"})
    path = write_v1("manifest_from_files", tmp_path, "brain_fastmri", rows, tmp_path / "m.json")
    cfg = _cfg(index_path=str(path), split_strategy="random", validation_split=0.5)
    rep = analyze_split_leakage(cfg, split_seed=0)
    assert rep.status == "refused" and rep.mode == "loader"
    assert "names patient '2022061001'" in rep.detail


def _few_shot_cfg(tmp_path: Path, seed: int | None) -> Any:
    from spectramr.config.schemas.data.split_domain import FewShotConfigSchema

    path = _v1(tmp_path / "pool.json", [f"sub-0{i}" for i in range(1, 7)])
    cfg = _cfg(index_path=path, split_strategy="random", validation_split=0.3)
    few = FewShotConfigSchema(num_subjects=2, seed=seed)
    cfg.data.split = cfg.data.split.model_copy(update={"few_shot": few})
    return cfg


def test_a_seedless_few_shot_draw_runs_with_the_derived_seed(tmp_path: Path) -> None:
    rep = analyze_split_leakage(_few_shot_cfg(tmp_path, None), split_seed=0, few_shot_seed=7)
    assert rep.status == "clean" and rep.n_train == 2


def test_a_seedless_few_shot_draw_without_a_derived_seed_raises_not_skips(tmp_path: Path) -> None:
    """Planted: before, the loader's FewShotError surfaced as a ``skipped`` audit."""
    with pytest.raises(ValueError, match="pass few_shot_seed"):
        analyze_split_leakage(_few_shot_cfg(tmp_path, None), split_seed=0)


def test_crate_leak_reads_rust_debug_escapes_json_rejects() -> None:
    """Planted: ``\\u{301}`` and ``\\0`` are Rust ``{:?}`` escapes; ``json.loads`` raised on them
    inside the except handler."""
    msg = (
        '2 subject(s) appear in more than one split (train and val), '
        'e.g. ["e\\u{301}", "a\\0b"]: that is patient-level leakage'
    )
    rep = crate_leak(ValueError(msg))
    assert rep is not None and rep.overlap == ("e\u0301", "a\x00b")


def test_crate_leak_keeps_an_unparsable_sample_whole() -> None:
    msg = "1 subject(s) appear in more than one split (train and val), e.g. [x]: that is data leakage"
    rep = crate_leak(ValueError(msg))
    assert rep is not None and rep.status == "leak" and rep.overlap == ("[x]",)
