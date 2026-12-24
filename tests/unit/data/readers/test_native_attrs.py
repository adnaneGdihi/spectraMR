"""The per-format attrs declarations: a key a format does not declare raises."""

from __future__ import annotations

import pytest

from spectramr.data.readers import native_attrs
from spectramr.data.readers.registry import READ_ATTR_KEYS


@pytest.mark.parametrize(
    "fmt", ["nifti", "dicom", "hdf5", "npy", "npz", "png", "metaimage", "nrrd"]
)
def test_array_readers_declare_the_base_set(fmt) -> None:
    assert native_attrs.DECLARED[fmt] >= native_attrs._BASE


def test_declared_keys_pass_through_unchanged() -> None:
    meta = {"source_format": "nifti", "scl_slope": 2.0}
    assert native_attrs.checked("nifti", meta) == meta


def test_an_undeclared_key_raises_naming_the_format_and_the_key() -> None:
    with pytest.raises(
        ValueError, match=r"dicom reader returned undeclared attrs \['frame_count'\]"
    ):
        native_attrs.checked("dicom", {"source_format": "dicom", "frame_count": 3})


def test_dicom_declares_the_mr_parameters_and_photometric() -> None:
    declared = native_attrs.DECLARED["dicom"]
    assert {"photometric", "frame", "repetition_time", "diffusion_b_value"} <= declared


def test_every_format_declares_its_source_format() -> None:
    assert all("source_format" in keys for keys in native_attrs.DECLARED.values())


def test_nifti_metaimage_and_nrrd_keys_are_read_attr_keys() -> None:
    # ISMRMRD, TWIX and .pt declare their own keys beside ReadAttrs (see its docstring).
    for fmt in ("nifti", "metaimage", "nrrd"):
        assert native_attrs.DECLARED[fmt] <= READ_ATTR_KEYS, fmt


def test_metaimage_and_nrrd_declare_the_simpleitk_frame_keys() -> None:
    frame = {"axis_order", "affine_frame", "affine_axes", "origin"}
    assert frame <= native_attrs.DECLARED["metaimage"]
    assert frame <= native_attrs.DECLARED["nrrd"]
