"""The shared refusal for a volume without ``file_id`` (SPEC-LIFECYCLE-001, ruling 2026-11-29)."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.data import plane as tio
from spectramr.data.file_identity import MissingFileIdError, require_file_id, require_file_ids


def test_a_present_file_id_is_returned_as_text() -> None:
    assert require_file_id({"file_id": "vol_1"}, dataset="d", where="w") == "vol_1"
    assert require_file_id(SimpleNamespace(file_id=7), dataset="d", where="w") == "7"
    subject = tio.Subject(img=tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 1)), file_id="s0")
    assert require_file_id(subject, dataset="d", where="w") == "s0"


@pytest.mark.parametrize("record", [{}, {"file_id": None}, {"file_id": ""}, "x.h5", object()])
def test_an_absent_file_id_is_refused_naming_dataset_consumer_and_record(record) -> None:
    with pytest.raises(MissingFileIdError, match=r"dataset 'm4raw'.*OOD-gate scoring"):
        require_file_id(record, dataset="m4raw", where="OOD-gate scoring")


def test_the_offending_record_is_named() -> None:
    with pytest.raises(MissingFileIdError, match=r"sub-03_T1w\.nii\.gz"):
        require_file_ids(
            [{"file_id": "a"}, {"primary_path": "/d/sub-03_T1w.nii.gz"}], dataset="d", where="w"
        )


def test_it_is_a_value_error() -> None:
    assert issubclass(MissingFileIdError, ValueError)


def test_the_check_and_its_error_are_the_crates() -> None:
    """One owner: the split guard and the OOD gate raise the same class from spectramr_io."""
    import spectramr_io

    assert MissingFileIdError is spectramr_io.MissingFileIdError
