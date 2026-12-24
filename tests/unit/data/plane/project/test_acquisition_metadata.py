"""``LoadAcquisitionMetadata`` on the plane: the wrapper around ``data/scan_sidecars.py``
refuses a publish list that drops a field, and names the subject in its refusals. The reads
and the vector packing are pinned by ``tests/unit/data/transforms/test_acquisition_metadata.py``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.config.schemas.data import AcquisitionMetadataConfigSchema
from spectramr.data.readers.acquisition_metadata import MissingAcquisitionMetadata
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T


def _subject(**extra):
    return build(T, {"input": ("scalar", torch.zeros(1, 2, 2, 1)), **extra})


def test_publish_params_constructor_lists_the_missing_fields_sorted() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="yaml_inline", fields=["TR", "TE"], defaults={"TR": 1.0, "TE": 2.0}
    )
    with pytest.raises(ValueError, match=r"missing \['B0', 'FA', 'TI'\]"):
        P.LoadAcquisitionMetadata(cfg, publish_params=True)


def test_the_strict_error_names_the_subject_by_its_name_key() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="yaml_inline", fields=["TE"], defaults={}, strict=True
    )
    with pytest.raises(MissingAcquisitionMetadata, match="subject 'subjA'"):
        P.LoadAcquisitionMetadata(cfg)(_subject(name="subjA"))


def test_the_file_name_is_the_subject_id_when_no_name_is_set(tmp_path: Path) -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="bids_json", fields=["TE"], defaults={}, strict=True
    )
    subject = _subject(source_path=str(tmp_path / "x_T1w.nii.gz"))
    with pytest.raises(MissingAcquisitionMetadata, match=r"subject 'x_T1w\.nii\.gz'"):
        P.LoadAcquisitionMetadata(cfg)(subject)


def test_a_file_source_without_any_path_raises_instead_of_using_defaults() -> None:
    cfg = AcquisitionMetadataConfigSchema(
        enabled=True, source="bids_json", fields=["TE"], defaults={"TE": 5.0}, strict=False
    )
    with pytest.raises(MissingAcquisitionMetadata, match="carries no path"):
        P.LoadAcquisitionMetadata(cfg)(_subject())
