"""Registry, routing and the shared equality helper's planted violations."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from spectramr.data.readers import Selector, read, register_reader, registered_readers
from spectramr.data.readers.registry import RawRecord, resolve_reader
from tests.unit.data.readers._equality import assert_record_equals
from tests.utils import h5_fixture as h5fx


def test_every_format_is_registered_and_available() -> None:
    readers = registered_readers()
    assert set(readers) == {
        "hdf5", "nifti", "dicom", "gipl", "metaimage", "nrrd",
        "npy", "npz", "png", "jpeg", "twix", "pt", "ismrmrd", "cfl", "mat",
        "bruker", "bruker_2dseq", "philips", "parrec", "ge",
    }  # fmt: skip


def test_unknown_extension_raises_with_the_registered_readers(tmp_path) -> None:
    p = tmp_path / "volume.xyz"
    p.write_bytes(b"not a known format" * 40)
    with pytest.raises(ValueError, match=r"no reader for .*registered readers.*hdf5.*nifti"):
        read(p)


def test_extension_cannot_be_claimed_twice() -> None:
    with pytest.raises(ValueError, match="already belongs to 'hdf5'"):
        register_reader("other_h5", extensions=(".h5",))(lambda *a: None)
    assert "other_h5" not in registered_readers()


def test_sniffing_routes_a_file_without_a_known_suffix(tmp_path) -> None:
    p = tmp_path / "raw.bin"
    with h5fx.File(p, "w") as f:
        f["kspace"] = np.arange(6, dtype=np.float32)
    assert resolve_reader(p).name == "hdf5"
    assert_record_equals(read(p), np.arange(6, dtype=np.float32))


def test_read_returns_the_one_raw_record(tmp_path) -> None:
    p = tmp_path / "a.h5"
    with h5fx.File(p, "w") as f:
        f["x"] = np.ones((2, 3), dtype=np.float32)
    record = read(p, Selector(key="x"))
    assert isinstance(record, RawRecord)
    assert record.attrs["source_format"] == "hdf5"


def test_the_record_has_one_name_and_one_payload_field() -> None:
    from spectramr.data.readers import registry

    assert "RawRecord" in registry.__all__
    assert not hasattr(registry, "Record")
    assert [f.name for f in dataclasses.fields(RawRecord)] == ["array", "attrs"]


def test_bare_index_is_a_selector(tmp_path) -> None:
    p = tmp_path / "a.h5"
    a = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    with h5fx.File(p, "w") as f:
        f["x"] = a
    assert_record_equals(read(p, 1), a[1])
    assert_record_equals(read(p, (slice(None), 2)), a[:, 2])


@pytest.mark.parametrize(
    "plant",
    [
        lambda a, aff: (a.T.copy(), aff),  # reoriented array
        lambda a, aff: (a[::-1].copy(), aff),  # flipped axis
        lambda a, aff: (a.astype(np.float64), aff),  # silent widening
        lambda a, aff: (a, aff @ np.diag([-1.0, 1, 1, 1])),  # wrong affine
    ],
    ids=["reoriented", "flipped", "widened", "wrong_affine"],
)
def test_equality_helper_rejects_planted_violations(plant) -> None:
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    aff = np.diag([1.0, 2.0, 3.0, 1.0])
    bad_array, bad_affine = plant(a, aff)
    record = RawRecord(array=torch.from_numpy(bad_array), attrs={"affine": bad_affine})
    with pytest.raises(AssertionError):
        assert_record_equals(record, a, affine=aff)
    assert_record_equals(
        RawRecord(array=torch.from_numpy(a.copy()), attrs={"affine": aff}), a, affine=aff
    )


def test_a_fortran_ordered_array_becomes_a_tensor_without_a_copy():
    # nibabel returns Fortran-ordered volumes; forcing C order would transpose-copy each one.
    import numpy as np

    from spectramr.data.readers.registry import as_tensor

    array = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    tensor = as_tensor(array)
    assert tensor.data_ptr() == array.ctypes.data
    assert tensor.stride() == tuple(s // array.itemsize for s in array.strides)


def test_a_strided_view_is_still_made_dense():
    import numpy as np

    from spectramr.data.readers.registry import as_tensor

    view = np.arange(24, dtype=np.float32).reshape(2, 3, 4)[:, ::2]
    assert as_tensor(view).is_contiguous()


def test_every_reader_keeps_its_attrs_inside_the_declared_keys(tmp_path) -> None:
    from spectramr.data.readers.registry import READ_ATTR_KEYS
    from tests.utils import nifti_fixture as nii

    nii.save(nii.Nifti1Image(np.zeros((3, 4, 2), np.float32), np.eye(4)), tmp_path / "v.nii.gz")
    with h5fx.File(tmp_path / "k.h5", "w") as f:
        f["kspace"] = np.zeros((2, 3), np.float32)
    for name in ("v.nii.gz", "k.h5"):
        record = read(tmp_path / name)
        assert set(record.attrs) <= READ_ATTR_KEYS, (name, set(record.attrs) - READ_ATTR_KEYS)
        assert {"source_format", "shape_on_disk", "disk_dtype"} <= set(record.attrs)


def test_an_undeclared_attrs_key_is_caught() -> None:
    from spectramr.data.readers.registry import READ_ATTR_KEYS

    planted = RawRecord(array=torch.zeros(1), attrs={"source_format": "x", "voxel_size_mm": 1.0})
    assert set(planted.attrs) - READ_ATTR_KEYS == {"voxel_size_mm"}


def test_read_headers_raises_for_unknown_formats_and_readers_without_a_header_path(
    tmp_path,
) -> None:
    from spectramr.data.readers import read_headers

    unknown = tmp_path / "volume.xyz"
    unknown.write_bytes(b"not a known format" * 40)
    with pytest.raises(ValueError, match="no reader for"):
        read_headers(unknown)
    with pytest.raises(NotImplementedError, match="'dicom' has no header-only path"):
        read_headers(tmp_path / "slice.dcm")


@pytest.mark.parametrize(
    ("selector", "reader", "suffix"),
    [
        (Selector(float_dtype="float32"), "hdf5", ".h5"),
        (Selector(mode="L"), "hdf5", ".h5"),
        (Selector(float_dtype="float64"), "png", ".png"),
        (Selector(mode="L"), "dicom", ".dcm"),
    ],
)
def test_a_reader_that_takes_no_float_dtype_or_mode_rejects_it(
    tmp_path, selector, reader, suffix
) -> None:
    path = tmp_path / f"x{suffix}"
    path.write_bytes(b"")
    option = "float_dtype" if selector.float_dtype else "mode"
    with pytest.raises(ValueError, match=rf"reader '{reader}'.*takes no {option}"):
        read(path, selector)


def test_read_headers_without_a_header_path_raises_naming_the_reader(tmp_path):
    from spectramr.data.readers import read_headers

    p = tmp_path / "a.npy"
    np.save(p, np.zeros((2, 3), "<f4"))
    with pytest.raises(NotImplementedError, match="reader 'npy' has no header-only path"):
        read_headers(p)
