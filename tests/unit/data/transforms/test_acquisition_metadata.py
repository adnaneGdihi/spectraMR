"""Characterization of ``data/scan_sidecars.py`` (acquisition path lookup, vector packing)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from spectramr.config.schemas.data import AcquisitionMetadataConfigSchema
from spectramr.data import scan_sidecars as am
import spectramr.data.plane as tio
from spectramr.data.readers.acquisition_metadata import MissingAcquisitionMetadata
from spectramr.data.plane.project.acquisition_metadata import LoadAcquisitionMetadata

_SCAN = {"TR": 500.0, "TE": 10.0, "TI": 0.0, "FA": 90.0, "B0": 3.0}


def _image(path: str | None = None) -> tio.ScalarImage:
    image = tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 1))
    if path is not None:
        image.path = Path(path)  # type: ignore[attr-defined]
    return image


def test_published_fields_are_the_five_in_batch_order() -> None:
    assert am._PUBLISHED_FIELDS == ("TR", "TE", "TI", "FA", "B0")


def test_find_image_path_prefers_source_path_over_an_image_path() -> None:
    subject = tio.Subject(input=_image("/img/in.nii.gz"), source_path="/src/s.h5")
    assert am.acquisition_image_path(subject) == Path("/src/s.h5")


def test_find_image_path_reads_a_named_image_in_key_order() -> None:
    subject = tio.Subject(target=_image("/img/t.nii"), hr=_image("/img/h.nii"))
    assert am.acquisition_image_path(subject) == Path("/img/h.nii")


def test_find_image_path_scans_images_outside_the_named_keys() -> None:
    subject = tio.Subject(other=_image("/img/o.nii"))
    assert am.acquisition_image_path(subject) == Path("/img/o.nii")


def test_find_image_path_is_none_for_tensor_only_subject() -> None:
    assert am.acquisition_image_path(tio.Subject(input=_image())) is None


def test_find_image_path_accepts_an_empty_source_path_as_the_current_directory() -> None:
    assert am.acquisition_image_path(tio.Subject(input=_image(), source_path="")) == Path(".")


def test_find_image_path_ignores_a_non_path_source_path() -> None:
    subject = tio.Subject(input=_image("/img/in.nii"), source_path=7)
    assert am.acquisition_image_path(subject) == Path("/img/in.nii")


def test_vector_converts_only_the_flip_angle_to_radians_and_is_float32() -> None:
    vec = am._acquisition_vector(dict(_SCAN), "s")
    assert vec.dtype == torch.float32
    assert vec.tolist() == pytest.approx([500.0, 10.0, 0.0, math.pi / 2, 3.0], rel=1e-6)


def test_vector_ignores_extra_metadata_keys() -> None:
    meta = {**_SCAN, "b_value": 1000.0}
    assert tuple(am._acquisition_vector(meta, "s").shape) == (5,)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_vector_raises_on_a_non_finite_field_and_names_the_subject(bad: float) -> None:
    with pytest.raises(MissingAcquisitionMetadata, match="subject 'subj-9'"):
        am._acquisition_vector({**_SCAN, "TI": bad}, "subj-9")


def test_vector_missing_field_is_a_plain_keyerror_not_the_named_error() -> None:
    meta = {k: v for k, v in _SCAN.items() if k != "B0"}
    with pytest.raises(KeyError) as info:
        am._acquisition_vector(meta, "s")
    assert type(info.value) is KeyError


def test_publish_params_constructor_lists_the_missing_fields_sorted() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="yaml_inline", fields=["TR", "TE"], defaults={"TR": 1.0, "TE": 2.0}
    )
    with pytest.raises(ValueError, match=r"missing \['B0', 'FA', 'TI'\]"):
        LoadAcquisitionMetadata(cfg, publish_params=True)


def test_transform_names_the_subject_by_its_name_key_in_the_strict_error() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="yaml_inline", fields=["TE"], defaults={}, strict=True
    )
    subject = tio.Subject(name="subjA", input=_image())
    with pytest.raises(MissingAcquisitionMetadata, match="subject 'subjA'"):
        LoadAcquisitionMetadata(cfg)(subject)


def test_transform_falls_back_to_the_file_name_as_the_subject_id(tmp_path: Path) -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="bids_json", fields=["TE"], defaults={}, strict=True
    )
    subject = tio.Subject(input=_image(), source_path=str(tmp_path / "x_T1w.nii.gz"))
    with pytest.raises(MissingAcquisitionMetadata, match=r"subject 'x_T1w\.nii\.gz'"):
        LoadAcquisitionMetadata(cfg)(subject)


def test_file_source_without_any_path_raises_instead_of_using_defaults() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="bids_json", fields=["TE"], defaults={"TE": 5.0}, strict=False
    )
    with pytest.raises(MissingAcquisitionMetadata, match="carries no path"):
        LoadAcquisitionMetadata(cfg)(tio.Subject(input=_image()))
