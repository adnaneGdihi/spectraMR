"""Every option a Rust dataset family plans (``datasets/planned.rs``) raises ``NotImplementedError``
with the one refusal text, from the shell, at the point the shell refused it before the list moved
to Rust; the first planned option in the list's order wins; ``refuse_unbuilt`` still refuses."""

from __future__ import annotations

import pytest

from spectramr.data.plane.datasets._refusal import planned
from tests.unit.data.plane.datasets.test_m4raw import files as m4raw_files  # noqa: F401
from tests.unit.data.plane.datasets.test_universal import files as universal_files  # noqa: F401

pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
from spectramr.data.m4raw.coil_map_source import CoilMapSource
from spectramr.data.plane._native import native
from spectramr.data.plane.datasets import m4raw, universal
from spectramr.data.staging.plane_sources import PLANE_SOURCES

U = ("UniversalMRIDataset", "universal_dataset.py")
M = ("M4RawRepetitionDataset", "m4raw_dataset.py")
CAL = {"acs_size": 24, "kernel_size": 6, "eigen_threshold": 0.02}
ONE = {"single_contrast": True}

UNIVERSAL = [
    ({"io_strategy": "dicom"}, "io_strategy='dicom'"),
    ({"paired_io_strategy": "nifti"}, "paired_io_strategy='nifti'"),
    ("estimate", "coil_map_source with missing='estimate'"),
    ("sensitivity", "loading sensitivity_path (the owner drops it silently)"),
]

SELF_CAL_R2R = {**ONE, "target_mode": "r2r", "n2n_pairing": "ordered"}
SELF_CAL_R2R["r2r_covariance_source"] = "self_calibrated"
FIT = "noise_covariance='published' without noise_covariance_root (the owner fits it per worker)"
M4RAW = [
    (
        {"coil_processing_mode": "rss", "phase_encode_axis": -1},
        "the cross-contrast route with 'phase_encode_axis' (the owner reads it nowhere there)",
    ),
    ("estimate", "coil_maps_missing='estimate' (ESPIRiT runs per item in the owner)"),
    ({**ONE, "r2r_covariance_source": "self_calibrated"}, FIT),
    # A self-calibrated split publishes the fit it splits with, so it is refused as published.
    (SELF_CAL_R2R, FIT),
]


def _index(source, entries, options):
    return native.DatasetIndex(source.kind, entries, source.options(options))


def _refuse(source, options):
    native.DatasetIndex.refuse(source.kind, source.options(options))


def _text(owner: tuple[str, str], what: str) -> str:
    return str(planned(*owner, what))


@pytest.mark.parametrize(("kw", "what"), UNIVERSAL)
def test_universal_planned_options(universal_files, tmp_path, kw, what):  # noqa: F811
    rec = {"primary_path": universal_files["multicoil"]}
    if kw == "estimate":
        kw = {"coil_map_source": CoilMapSource(tmp_path, "estimate", CAL)}
    if kw == "sensitivity":
        kw, rec = {}, dict(rec, sensitivity_path="/x.pt")
    with pytest.raises(NotImplementedError) as e:
        universal.UniversalMRIDataset([rec], **kw)
    assert str(e.value) == _text(U, what)


@pytest.mark.parametrize(("kw", "what"), M4RAW)
def test_m4raw_planned_options(m4raw_files, tmp_path, kw, what):  # noqa: F811
    if kw == "estimate":
        kw = {**ONE, "coil_maps_root": tmp_path, "coil_maps_missing": "estimate"}
        kw["coil_processing_mode"] = "none"
    for build in (m4raw.M4RawRepetitionDataset, m4raw.M4RawRepetitionDataset.refuse_unbuilt):
        with pytest.raises(NotImplementedError) as e:
            build(m4raw_files, **kw)
        assert str(e.value) == _text(M, what)


def test_the_first_planned_option_in_list_order_wins(universal_files, m4raw_files, tmp_path):  # noqa: F811
    rec = [{"primary_path": universal_files["multicoil"]}]
    with pytest.raises(NotImplementedError) as e:
        universal.UniversalMRIDataset(rec, paired_io_strategy="nifti", io_strategy="dicom")
    assert str(e.value) == _text(U, "io_strategy='dicom'")
    maps = {"coil_maps_root": tmp_path, "coil_maps_missing": "estimate"}
    with pytest.raises(NotImplementedError) as e:
        m4raw.M4RawRepetitionDataset(
            m4raw_files, **SELF_CAL_R2R, **maps, coil_processing_mode="none"
        )
    assert "coil_maps_missing" in str(e.value)


def test_a_planned_option_on_a_real_index_raises_before_the_others_are_read():
    with pytest.raises(NotImplementedError, match="io_strategy='nifti'"):
        _index(universal.SOURCE, [], [("io_strategy", "nifti")])


def test_refuse_rejects_a_name_the_family_does_not_plan():
    with pytest.raises(ValueError, match="plans no option"):
        _refuse(universal.SOURCE, [("bogus", True)])
    with pytest.raises(ValueError, match="plans no option"):
        _refuse(PLANE_SOURCES["m4raw_triplet"], [("single_contrast", False)])
    _refuse(m4raw.SOURCE, [])


# ``bids_paired`` and ``field_ref`` are one ``volume`` member (``layout="images"``), so one text.
IMAGES = (
    "BidsPairedDataset/FieldRefDataset",
    "bids_paired_dataset.py, field_ref_dataset.py",
)
NIFTI_FAMILIES = [
    (
        PLANE_SOURCES["nifti"],
        U,
        "file_format",
        "a '.h5' file under dataset_type='dicom', which the reader facade reads as neither "
        "DICOM nor NIfTI",
    ),
    (
        PLANE_SOURCES["bids_paired"],
        IMAGES,
        "file_format",
        "a '.h5' file (only .nii and .nii.gz are read)",
    ),
    (
        PLANE_SOURCES["field_ref"],
        IMAGES,
        "file_format",
        "a '.h5' file (only .nii and .nii.gz are read)",
    ),
]
UNIVERSAL_NIFTI = [
    (
        "paired_io_strategy",
        "fastmri_h5",
        "paired_io_strategy='fastmri_h5' under io_strategy='nifti'",
    ),
    ("coil_processing_mode", "rss", "coil_processing_mode='rss' under io_strategy='nifti'"),
    ("coil_plan", True, "a coil_plan under io_strategy='nifti'"),
    ("coil_maps", True, "coil_map_source under io_strategy='nifti'"),
    ("sensitivity_path", True, "loading sensitivity_path under io_strategy='nifti'"),
    (
        "dicom_files",
        "/d/s1.dcm",
        "the file '/d/s1.dcm' under dataset_type='nifti', which reads only .nii and .nii.gz "
        "(dataset_type 'dicom' reads DICOM files and series)",
    ),
    (
        "nifti_files",
        "/d/a.nii",
        "the NIfTI file '/d/a.nii' under dataset_type='dicom' (dataset_type 'nifti' reads it)",
    ),
]


@pytest.mark.parametrize(("name", "value", "what"), UNIVERSAL_NIFTI)
def test_universal_nifti_planned_texts(name, value, what):
    with pytest.raises(NotImplementedError) as e:
        _refuse(PLANE_SOURCES["nifti"], [(name, value)])
    assert str(e.value) == _text(U, what)


@pytest.mark.parametrize(("source", "owner", "name", "what"), NIFTI_FAMILIES)
def test_nifti_families_refuse_by_name_and_reject_unknown_options(source, owner, name, what):
    with pytest.raises(NotImplementedError) as e:
        _refuse(source, [(name, ".h5")])
    assert str(e.value) == _text(owner, what)
    with pytest.raises(ValueError, match="plans no option"):
        _refuse(source, [("bogus", 1)])
    plan = [("precision", "single"), ("compute", None)]
    with pytest.raises(ValueError, match='no option "bogus"'):
        _index(source, [], [*plan, ("bogus", 1)])
