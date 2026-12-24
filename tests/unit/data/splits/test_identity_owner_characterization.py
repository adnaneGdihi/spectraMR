"""Regression golden: the split identity of records copied from the real manifests.

The identity resolver is ``spectramr_io``'s (``splits/identity.rs``), reached through
``split_utils``. Before the retired Python resolver was deleted, both ran on all 51 manifests
under ``data/manifests`` (27,526 records): ``record_split_key`` and ``records_digest`` agreed on
every record, and the identity differed on 10,186 records only, all unstamped M4Raw release names
that Python keyed on the file and the crate keys on the patient. The ``retired`` column records
what the Python resolver returned, so the one deliberate difference stays visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import spectramr_io as io

from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.manifest_v1 import ManifestRefusedError, write_v1
from spectramr.data.splits.split_guard import assert_disjoint_subjects, records_digest
from spectramr.data.splits.split_utils import record_split_identity, record_split_key
from tests.utils.data_config_stub import DataConfigStub

pytestmark = pytest.mark.unit

_M4 = "databases/m4raw/data/multicoil_train/multicoil_train_image/kspace/"
_HASH = "0beb8905d9b7fad304389b9d4263c57d5b069257ea0fdc5bf7f2675608a47406"

#: (manifest, record, identity, retired Python identity when it differed, split key)
GOLDEN: list[tuple[str, dict[str, Any], tuple[str, str], tuple[str, str] | None, str]] = [
    (
        "m4raw_train_slicechunked",
        {"relative_path": "2022061001_FLAIR01.h5", "file_id": "2022061001_FLAIR01"},
        ("2022061001", "m4raw_name"),
        ("2022061001_flair01.h5", "file"),
        "2022061001_FLAIR01.h5",
    ),
    (
        "m4raw_train_slicechunked",
        {"relative_path": "2022061001_T101.h5", "file_id": "2022061001_T101"},
        ("2022061001", "m4raw_name"),
        ("2022061001_t101.h5", "file"),
        "2022061001_T101.h5",
    ),
    (
        "m4raw_multicoil_val_slicechunked",
        {"relative_path": "2022061203_FLAIR01.h5", "file_id": "2022061203_FLAIR01"},
        ("2022061203", "m4raw_name"),
        ("2022061203_flair01.h5", "file"),
        "2022061203_FLAIR01.h5",
    ),
    (
        "m4raw_multicoil_train_kspace",
        {
            "relative_path": _M4 + "2022061001_FLAIR01_compressed.pt",
            "file_id": "2022061001_FLAIR01_compressed",
        },
        ((_M4 + "2022061001_flair01_compressed.pt").casefold(), "file"),
        None,
        _M4 + "2022061001_FLAIR01_compressed.pt",
    ),
    (
        "fastmri_knee_singlecoil",
        {"relative_path": "file1000001.h5", "file_id": "file1000001"},
        ("file1000001.h5", "file"),
        None,
        "file1000001.h5",
    ),
    (
        "fastmri_knee_singlecoil_split_train",
        {"relative_path": "file1000001.h5", "file_id": "file1000001", "patient_id": _HASH},
        (_HASH, "subject_field"),
        None,
        _HASH,
    ),
    (
        "ulf_paired_brain_image_normalized",
        {
            "relative_path": "isotropic/sub-0001/anat/sub-0001_acq-ulf_rec-iso_ADC.nii.gz",
            "file_id": "sub-0001_acq-ulf_rec-iso_ADC",
        },
        ("sub-0001", "subject_label"),
        None,
        "sub-0001",
    ),
    (
        "mrixfields2026_train",
        {
            "relative_path": "Training_prospective/T1W/0.1T/P_T1W_0.1T_0006.nii.gz",
            "file_id": "P_T1W_0.1T_0006",
            "subject_id": "Training_prospective_0006",
        },
        ("training_prospective_0006", "subject_field"),
        None,
        "Training_prospective_0006",
    ),
    (
        "cambridge_federated",
        {
            "relative_path": "maps1_5T_SiteA/maps1_5T_SiteA/Sub1_rep1_1p5T_P49664M0.nii",
            "file_id": "1.5T_SiteA_Sub1_rep1_M0",
            "subject_id": "1.5T_SiteA_Sub1_rep1",
        },
        ("1.5t_sitea_sub1_rep1", "subject_field"),
        None,
        "1.5T_SiteA_Sub1_rep1",
    ),
    (
        "ulf_paired_v6",
        {
            "subject_id": "0011",
            "primary_path": "databases/ulf_paired/preprocessed/sub-0011/sub-0011_FLAIR_ulf.nii.gz",
            "file_id": "sub-0011_FLAIR_ulf",
        },
        ("0011", "subject_field"),
        None,
        "0011",
    ),
]
_RECORDS = [g[1] for g in GOLDEN]
#: ``records_digest`` of ``_RECORDS``; equal under the retired Python digest.
_DIGEST = "9afa29baefc4b308b427faf60d9de5ac6f98d5949bcb74b27a508f2b7520dd31"


@pytest.mark.parametrize(
    ("record", "identity", "key"), [g[1:3] + g[4:] for g in GOLDEN], ids=[g[0] for g in GOLDEN]
)
def test_the_identity_and_key_of_a_real_record(record, identity, key) -> None:
    assert record_split_identity(record) == identity
    assert record_split_key(record) == key


def test_the_one_retired_difference_is_the_m4raw_patient() -> None:
    differed = [(g[2], g[3]) for g in GOLDEN if g[3] is not None]
    assert differed
    for retired_now, retired_then in differed:
        assert retired_now[1] == "m4raw_name"
        assert retired_then is not None and retired_then[1] == "file"


def test_the_columnar_resolver_agrees_with_the_record_one() -> None:
    keys = ("subject_id", "patient_id", "relative_path", "primary_path", "file_id")
    columns = {k: [r.get(k) for r in _RECORDS] for k in keys}
    assert [tuple(i) for i in io.record_identities(columns)] == [g[2] for g in GOLDEN]


def test_the_digest_of_the_golden_records() -> None:
    assert records_digest(_RECORDS) == _DIGEST


def test_the_guard_stamps_m4raw_patients_not_files() -> None:
    m4 = _RECORDS[:2]  # one patient, two contrasts
    stamp = assert_disjoint_subjects({"train": m4}, dataset="m4raw")["train"]
    assert (stamp["n_identities"], stamp["identity_source"]) == (1, "m4raw_name")


# --- the loader's own routes ----------------------------------------------------------------

RANDOM = {"kind": "random", "val_fraction": 0.5, "test_fraction": 0.0, "group_by_identity": True}


def _manifest(root: Path, rows: list[tuple[str, str]], name: str) -> str:
    for path, _ in rows:
        (root / path).touch()
    records = [{"path": p, "subject_id": s, "contrast": "T1"} for p, s in rows]
    return str(write_v1("manifest_from_files", root, "brain_fastmri", records, root / name))


def _m4raw_pool(root: Path, names: list[str], contrasts: list[str] | None) -> DataConfigStub:
    ManifestLoader.clear_cache()
    return DataConfigStub(
        dataset_type="m4raw",
        index_path=_manifest(root, [(f"{n}.h5", n) for n in names], "m4.json"),
        validation_index_path=None,
        split_strategy="random",
        validation_split=0.5,
        contrasts=contrasts,
    )


_PARSED = ["2022061001_T101", "2022061001_T102", "2022061002_T101", "2022061003_T101"]


@pytest.mark.parametrize("contrasts", [None, ["T1"]])
def test_an_m4raw_pool_with_an_unparsed_name_is_refused_on_both_routes(tmp_path, contrasts) -> None:
    """The crate's ``naming="m4raw"`` read refuses ``scan`` before a contrast filter runs."""
    with pytest.raises(ManifestRefusedError, match="'scan'"):
        ManifestLoader.load_index(_m4raw_pool(tmp_path, [*_PARSED, "scan"], contrasts), 0)


@pytest.mark.parametrize(
    ("contrasts", "subjects"),
    [(None, set(_PARSED)), (["T1"], {"2022061001", "2022061002", "2022061003"})],
)
def test_both_pool_routes_keep_a_patient_whole(tmp_path, contrasts, subjects) -> None:
    """Only the contrast-filtered route stamps the patient over a file-id ``subject_id``."""
    index = ManifestLoader.load_index(_m4raw_pool(tmp_path, _PARSED, contrasts), 0)
    sides = [{r["file_id"] for r in side} for side in (index.train, index.val)]
    assert any(set(_PARSED[:2]) <= s for s in sides)
    assert {r["subject_id"] for r in index.train + index.val} == subjects
