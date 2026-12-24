"""NIfTI reader: equals nibabel and ``decode``; a selector never decodes the whole volume."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.encodings import decode
from spectramr.data.readers import read
from tests.unit.data.readers._equality import assert_record_equals
from tests.utils.nibabel_oracle import nib

ArrayProxy = nib.arrayproxy.ArrayProxy

pytestmark = pytest.mark.differential

AFFINE = np.array([[0.9, 0, 0, -10.0], [0, 1.1, 0, 4.0], [0, 0, 2.5, 7.0], [0, 0, 0, 1]])


def _save(path, array, slope=None, inter=None):
    img = nib.Nifti1Image(array, AFFINE)
    if slope is not None:
        img.header.set_slope_inter(slope, inter)
    nib.save(img, str(path))
    return path


def test_scaled_int16_equals_decode_and_nibabel(tmp_path) -> None:
    raw = np.random.default_rng(0).integers(-3000, 3000, (9, 7, 5)).astype(np.int16)
    p = _save(tmp_path / "s.nii.gz", raw, 0.0371, 12.3)
    img = nib.load(str(p))
    expected = decode(np.asarray(img.dataobj.get_unscaled()), img.dataobj.slope, img.dataobj.inter)
    record = read(p)
    assert_record_equals(record, expected, affine=np.asarray(img.affine, dtype=np.float64))
    assert record.array.numpy().tobytes() == img.get_fdata(dtype=np.float32).tobytes()
    assert record.attrs["scaling_applied"] and record.attrs["disk_dtype"] == np.int16
    assert_record_equals(read(p, (slice(None), 2)), expected[:, 2])


def test_float64_4d_is_returned_as_stored(tmp_path) -> None:
    data = np.random.default_rng(1).standard_normal((6, 5, 4, 3))
    p = _save(tmp_path / "v.nii", data)
    img = nib.load(str(p))
    record = read(p)
    assert_record_equals(record, np.asarray(img.dataobj), affine=np.asarray(img.affine))
    assert record.attrs["shape_on_disk"] == (6, 5, 4, 3)
    assert record.attrs["spacing"] == pytest.approx(img.header.get_zooms())
    assert_record_equals(read(p, (Ellipsis, 1)), np.asarray(img.dataobj[..., 1]))


def test_sniffed_file_without_suffix(tmp_path) -> None:
    data = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    p = _save(tmp_path / "x.nii", data)
    affine = np.asarray(nib.load(str(p)).affine, dtype=np.float64)
    assert_record_equals(read(p.rename(tmp_path / "x")), data, affine=affine)


def test_the_python_reader_emits_the_declared_nifti_keys(tmp_path) -> None:
    from spectramr.data.readers import native_attrs

    path = tmp_path / "v.nii"
    nib.Nifti1Image(np.zeros((2, 3, 4, 2), np.float32), np.eye(4)).to_filename(path)
    from spectramr.data.readers import Selector

    assert set(read(path).attrs) == native_attrs.DECLARED["nifti"]
    assert set(read(path, Selector(float_dtype="float64")).attrs) == native_attrs.DECLARED["nifti"]


def test_headers_give_the_stored_shape_and_dtype_without_decoding(tmp_path, monkeypatch) -> None:
    from spectramr.data.readers import read_headers

    p = _save(tmp_path / "s.nii.gz", np.zeros((5, 4, 3), np.int16), slope=2.0, inter=1.0)
    monkeypatch.setattr(ArrayProxy, "_get_unscaled", lambda *a, **k: pytest.fail("decoded"))
    (header,) = read_headers(p)
    assert (header.key, header.shape, header.dtype) == (None, (5, 4, 3), np.dtype(np.int16))


@pytest.mark.differential
@pytest.mark.parametrize("float_dtype", ["float32", "float64"])
@pytest.mark.parametrize("suffix", [".nii.gz", ".hdr"])
def test_float_dtype_equals_get_fdata_of_that_dtype(tmp_path, float_dtype, suffix) -> None:
    from spectramr.data.readers import Selector

    data = (np.arange(60).reshape(5, 4, 3) - 20).astype(np.int16)
    cls = nib.Nifti1Pair if suffix == ".hdr" else nib.Nifti1Image
    img = cls(data, np.diag([1.0, 2.0, 3.0, 1.0]))
    img.header.set_slope_inter(0.3, 7.0)
    path = tmp_path / f"v{suffix}"
    nib.save(img, str(path))
    want = nib.load(str(path)).get_fdata(dtype=np.dtype(float_dtype))
    got = read(path, Selector(float_dtype=float_dtype)).array.numpy()
    assert got.dtype == want.dtype and np.array_equal(got, want)
