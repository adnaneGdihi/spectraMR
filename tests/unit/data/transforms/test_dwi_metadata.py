"""Characterization of the DWI sidecar lookup and parsing (``data/scan_sidecars.py``) and its twin."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data import scan_sidecars as dm
from spectramr.data.plane.project.dwi_metadata import LoadDWIMetadata
from spectramr.data.scan_sidecars import parse_bval_file, parse_bvec_file


def _image(path: str | None = None) -> tio.ScalarImage:
    image = tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 1))
    if path is not None:
        image.path = Path(path)  # type: ignore[attr-defined]
    return image


def test_subject_path_keys_are_pinned_in_lookup_order() -> None:
    assert dm._SUBJECT_PATH_KEYS == (
        "source_path",
        "input_path",
        "image_path",
        "primary_path",
        "target_path",
    )


def test_find_image_path_reads_recorded_keys_in_order() -> None:
    subject = tio.Subject(input=_image(), target_path="/t.nii", primary_path="/p.nii")
    assert dm.dwi_image_path(subject) == Path("/p.nii")


def test_find_image_path_skips_an_empty_string_key() -> None:
    subject = tio.Subject(input=_image(), source_path="", input_path="/i.nii")
    assert dm.dwi_image_path(subject) == Path("/i.nii")


def test_find_image_path_ignores_images_outside_the_named_keys() -> None:
    assert dm.dwi_image_path(tio.Subject(other=_image("/o.nii"))) is None


def test_find_image_path_ignores_a_non_path_recorded_value() -> None:
    assert dm.dwi_image_path(tio.Subject(input=_image(), source_path=7)) is None


def test_find_image_path_named_images_follow_the_input_mri_image_hr_target_order() -> None:
    subject = tio.Subject(target=_image("/t.nii"), image=_image("/im.nii"), mri=_image("/m.nii"))
    assert dm.dwi_image_path(subject) == Path("/m.nii")


@pytest.mark.parametrize(
    ("name", "bval", "bvec"),
    [
        ("a.nii.gz", "a.bval", "a.bvec"),
        ("a.nii", "a.bval", "a.bvec"),
        ("a.b.nii.gz", "a.b.bval", "a.b.bvec"),
        ("a.mgz", "a.mgz.bval", "a.mgz.bvec"),
        ("a", "a.bval", "a.bvec"),
    ],
)
def test_sidecar_names_strip_only_nii_suffixes(
    tmp_path: Path, name: str, bval: str, bvec: str
) -> None:
    (tmp_path / bval).write_text("0")
    (tmp_path / bvec).write_text("0\n0\n0")
    found = dm._find_dwi_sidecars(tmp_path / name)
    assert found == (tmp_path / bval, tmp_path / bvec)


def test_sidecar_lookup_reports_each_missing_file_as_none(tmp_path: Path) -> None:
    (tmp_path / "a.bval").write_text("0")
    assert dm._find_dwi_sidecars(tmp_path / "a.nii.gz") == (tmp_path / "a.bval", None)
    assert dm._find_dwi_sidecars(tmp_path / "zz.nii.gz") == (None, None)


def test_parse_bval_accepts_tabs_crlf_and_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "x.bval"
    path.write_text("0\t1000\r\n\r\n2000  3000\n")
    assert parse_bval_file(path) == [0.0, 1000.0, 2000.0, 3000.0]


def test_parse_bval_of_an_empty_file_is_an_empty_list(tmp_path: Path) -> None:
    path = tmp_path / "x.bval"
    path.write_text("")
    assert parse_bval_file(path) == []


def test_parse_bval_raises_on_a_non_numeric_token(tmp_path: Path) -> None:
    path = tmp_path / "x.bval"
    path.write_text("0 abc")
    with pytest.raises(ValueError, match="could not convert"):
        parse_bval_file(path)


def test_parse_bvec_ignores_blank_lines_and_transposes(tmp_path: Path) -> None:
    path = tmp_path / "x.bvec"
    path.write_text("\n1 0\n\n0 1\n0 0\n")
    assert parse_bvec_file(path) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def test_parse_bvec_of_an_empty_file_raises_on_row_count(tmp_path: Path) -> None:
    path = tmp_path / "x.bvec"
    path.write_text("")
    with pytest.raises(ValueError, match="Expected 3 rows"):
        parse_bvec_file(path)


def _write_sidecars(tmp_path: Path, bvals: str, bvec_rows: list[str]) -> Path:
    (tmp_path / "s.bval").write_text(bvals)
    (tmp_path / "s.bvec").write_text("\n".join(bvec_rows) + "\n")
    return tmp_path / "s.nii.gz"


def test_transform_resolves_a_file_that_does_not_exist_through_source_path(tmp_path: Path) -> None:
    image = _write_sidecars(tmp_path, "0 1000", ["0 1", "0 0", "0 0"])
    out = LoadDWIMetadata(strict=True)(tio.Subject(input=_image(), source_path=str(image)))
    assert out["n_directions"] == 2
    assert out["b_values"].dtype == torch.float32 and tuple(out["b_vectors"].shape) == (2, 3)


def test_transform_lenient_length_mismatch_warns_and_attaches_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    image = _write_sidecars(tmp_path, "0 1000 2000", ["0 1", "0 0", "0 0"])
    with caplog.at_level(logging.WARNING, logger=dm.logger.name):
        out = LoadDWIMetadata(strict=False)(tio.Subject(input=_image(), source_path=str(image)))
    assert "b_values" not in out and "n_directions" not in out
    assert "3 b-values but 2 bvecs" in caplog.text


def test_transform_strict_names_both_missing_sidecars(tmp_path: Path) -> None:
    subject = tio.Subject(input=_image(), source_path=str(tmp_path / "none.nii.gz"))
    with pytest.raises(FileNotFoundError, match=r"missing \['bval', 'bvec'\]"):
        LoadDWIMetadata(strict=True)(subject)


def test_b_values_the_record_carried_are_kept_without_a_source_file() -> None:
    carried = torch.tensor([0.0, 1000.0])
    out = LoadDWIMetadata(strict=True)(tio.Subject(input=_image(), b_values=carried))
    assert out["b_values"].tolist() == [0.0, 1000.0]


def test_planted_vectors_declared_beside_the_records_own_b_values_raise_or_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The record's b-values once returned early, so nothing said that the vectors were absent."""

    def subject() -> tio.Subject:
        return tio.Subject(input=_image(), b_values=torch.tensor([0.0, 1000.0]))

    with pytest.raises(ValueError, match=r"reads no \.bvec file"):
        LoadDWIMetadata(strict=True, needs_vectors=True)(subject())
    with caplog.at_level(logging.WARNING, logger=dm.logger.name):
        out = LoadDWIMetadata(needs_vectors=True)(subject())
    assert "b_vectors are absent" in caplog.text and "b_vectors" not in out
    assert out["b_values"].tolist() == [0.0, 1000.0]
