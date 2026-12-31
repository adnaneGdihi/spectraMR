"""The external datasets are found by their published names. The files here are synthetic."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch

from spectramr.data.encodings import write_nifti
from spectramr.data.external_scans import (
    EXTERNAL_SCANS,
    SHARED_PEOPLE,
    dataset_folder,
    find_scans,
    read_scan,
)

LEIDEN = "repeatability_share_data"
DOUBLE = "Undersampling_double_sessions"
FILES = {
    "leiden_47mt": {
        "image_47mt": [
            f"{LEIDEN}/sub-01/ses-lab01/anat/sub-01_ses-lab01_T1w.nii.gz",
            f"{LEIDEN}/sub-01/ses-lab01/anat/sub-01_ses-lab01_acq-IR_T1w.nii.gz",
        ],
        "kspace_47mt": [f"{LEIDEN}/k-space_data/01/T1w_TSE_Lab1.h5"],
        "image_3t": [f"{LEIDEN}/3T_Data_defaced/01/anat/sub-01_acq-highres_T1w.nii.gz"],
        "undersampled_image_47mt": [f"{DOUBLE}/sub-02/anat/sub-02_acq-R1PF_T2w.nii.gz"],
        "undersampled_kspace_47mt": [f"{DOUBLE}/ISMRMRD/02/R1PF_T2w.h5"],
    },
    "osi2one_47mt_recon": {
        "kspace_47mt": [
            "groupA/groupA/noise_corr_on/03/T1w_TSE_Lab1.h5",
            "groupB/groupB/noise_corr_on/03/T1w_TSE_Lab1.h5",
        ],
        "kspace_47mt_uncorrected": ["groupA/groupA/noise_corr_off/03/T1w_TSE_Lab1.h5"],
        "image_47mt": ["groupA/groupA/noise_corr_on/03/T1w_TSE_Lab1.dcm"],
    },
    "nist_diffusion_64mt": {
        "image_64mt": ["db/participant00/adc_64mT.hdf5", "db/participant00/dwi_xx_64mT.hdf5"],
        "image_3t": ["db/participant00/adc_3T.hdf5"],
        "image_3t_high": ["db/participant00/adc_3T_high.hdf5"],
        "nifti_3t_high": ["db/participant00/t1w_3T_high.nii"],
        "labels": ["db/participant00/segmentation.hdf5"],
        "labels_high": ["db/participant00/segmentation_high.hdf5"],
    },
}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / "repo"))
    monkeypatch.setenv("SPECTRAMR_DATA_ROOT", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.mark.parametrize("dataset", sorted(EXTERNAL_SCANS))
@pytest.mark.parametrize("below", ["databases/external", "external"])
def test_every_kind_finds_its_own_files_and_no_others(root, dataset, below):
    folder = root / below / dataset / "extracted"
    for names in FILES[dataset].values():
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).touch()
    # A name whose repeated subject disagrees is not a scan of either person.
    (folder / f"{LEIDEN}/sub-01/ses-lab01/anat").mkdir(parents=True, exist_ok=True)
    (folder / f"{LEIDEN}/sub-01/ses-lab01/anat/sub-09_ses-lab01_T1w.nii.gz").touch()
    assert set(FILES[dataset]) == set(EXTERNAL_SCANS[dataset])
    for kind, names in FILES[dataset].items():
        found = [str(s.path.relative_to(folder)) for s in find_scans(dataset, kind)]
        assert sorted(found) == sorted(names)


def test_the_fields_of_a_name(root):
    folder = root / "external/leiden_47mt"
    path = folder / FILES["leiden_47mt"]["image_47mt"][1]
    path.parent.mkdir(parents=True)
    path.touch()
    (scan,) = find_scans("leiden_47mt", "image_47mt")
    assert (scan.subject, scan.session, scan.contrast) == ("01", "lab01", "acq-IR_T1w")
    assert scan.field_t == 0.047
    assert scan.row()["person"] == "01" and scan.row()["path"] == str(path)


@pytest.mark.parametrize("dataset", sorted(EXTERNAL_SCANS))
def test_a_missing_folder_names_the_dataset_the_folder_and_the_setting(root, dataset, tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        dataset_folder(dataset)
    for word in (dataset, f"databases/external/{dataset}", "SPECTRAMR_DATA_ROOT", "--root"):
        assert word in str(error.value)
    with pytest.raises(FileNotFoundError, match="nowhere"):
        find_scans(dataset, next(iter(EXTERNAL_SCANS[dataset])), root=tmp_path / "nowhere")


def test_a_given_folder_and_pattern_replace_the_published_ones(tmp_path):
    (tmp_path / "p7").mkdir()
    (tmp_path / "p7" / "T1w.nii").touch()
    found = find_scans(
        "leiden_47mt", "image_47mt", root=tmp_path, pattern="p{subject}/{contrast}.nii"
    )
    assert [(s.subject, s.contrast) for s in found] == [("7", "T1w")]
    with pytest.raises(FileNotFoundError, match="--pattern"):
        find_scans("leiden_47mt", "image_47mt", root=tmp_path)
    for bad in ("{subject}.nii", "{subject}/{contrast}_{echo}.nii"):
        with pytest.raises(ValueError, match="pattern"):
            find_scans("leiden_47mt", "image_47mt", root=tmp_path, pattern=bad)


def test_unknown_names_raise(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        find_scans("leiden", "image_47mt")
    with pytest.raises(ValueError, match="has no kind"):
        find_scans("leiden_47mt", "image_64mt", root=tmp_path)


def test_a_file_is_read_and_an_undocumented_array_must_be_named(tmp_path):
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    folder = tmp_path / "participant00"
    folder.mkdir()
    with h5py.File(folder / "adc_64mT.hdf5", "w") as f:
        f["group/adc"] = values
    (scan,) = find_scans("nist_diffusion_64mt", "image_64mt", root=tmp_path)
    with pytest.raises(ValueError, match="group/adc"):
        read_scan(scan)
    assert torch.equal(
        torch.as_tensor(read_scan(scan, key="group/adc").array), torch.tensor(values)
    )
    write_nifti(torch.tensor(values)[None], np.eye(4), folder / "t1w_3T_high.nii")
    (scan,) = find_scans("nist_diffusion_64mt", "nifti_3t_high", root=tmp_path)
    assert read_scan(scan).array.shape == (2, 3, 4)


def test_shared_people_are_declared_from_both_sides():
    assert SHARED_PEOPLE["osi2one_47mt_recon"] == "leiden_47mt"
    for one, other in SHARED_PEOPLE.items():
        assert SHARED_PEOPLE[other] == one and {one, other} <= set(EXTERNAL_SCANS)
