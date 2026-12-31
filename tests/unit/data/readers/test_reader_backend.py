"""The readers are the Rust ones: the retired selector raises, ``read()`` reaches the extension and the stamp names it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.core import native_extension
from spectramr.core.env import reject_retired_selector
from spectramr.data.readers import native as native_readers
from spectramr.data.readers import read, reader_backend, registered_readers
from tests.utils import nifti_fixture as nii


def _nifti(tmp_path, name, dtype, scale=None):
    data = np.random.default_rng(0).integers(-500, 500, (6, 5, 4)).astype(dtype)
    img = nii.Nifti1Image(data, np.diag([1.5, 2.0, 3.0, 1.0]))
    if scale:
        img.header.set_slope_inter(*scale)
    path = tmp_path / name
    nii.save(img, path)
    return path


def _same(a, b) -> None:
    assert a.array.dtype == b.array.dtype and tuple(a.array.shape) == tuple(b.array.shape)
    assert torch.equal(a.array, b.array)
    for key in (
        "source_format",
        "shape_on_disk",
        "scaling_applied",
        "spacing",
        "scl_slope",
        "scl_inter",
    ):
        assert a.attrs[key] == b.attrs[key], key
    assert np.dtype(a.attrs["disk_dtype"]) == np.dtype(b.attrs["disk_dtype"])
    if a.attrs.get("affine") is not None:
        assert np.array_equal(a.attrs["affine"], b.attrs["affine"])


def _fake_extension(monkeypatch, **functions) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", SimpleNamespace(**functions))



@pytest.mark.differential
@pytest.mark.parametrize(
    ("name", "dtype", "scale"),
    [
        ("a.nii.gz", np.int16, None),
        ("b.nii", np.int16, (0.5, -3.0)),
        ("c.nii.gz", np.float32, None),
    ],
)
def test_native_nifti_equals_nibabel(tmp_path, name, dtype, scale) -> None:
    nib = pytest.importorskip("nibabel")
    path = _nifti(tmp_path, name, dtype, scale)
    want = np.asanyarray(nib.load(str(path)).dataobj)
    got = read(path).array.numpy()
    assert got.shape == want.shape and np.array_equal(got, want.astype(got.dtype))


def test_read_reaches_the_rust_function(tmp_path, monkeypatch) -> None:
    path = _nifti(tmp_path, "v.nii.gz", np.int16)
    calls: list[str] = []

    def stub(p, index, float_dtype):
        calls.append(p)
        return np.zeros((6, 5, 4), np.int16), {"source_format": "nifti", "disk_dtype": "int16"}

    _fake_extension(monkeypatch, read_nifti=stub, read_nifti_into=None)
    read(path)
    assert calls == [str(path)]


def test_dicom_routes_to_the_native_function(tmp_path, monkeypatch) -> None:
    seen = []

    def stub(path, selector, float_dtype, force, rescale, volume):
        seen.append((path, selector, float_dtype, force, rescale, volume))
        return np.zeros((2, 2), np.int16), {"source_format": "dicom", "disk_dtype": "int16"}

    _fake_extension(monkeypatch, read_dicom=stub)
    (tmp_path / "x.dcm").write_bytes(b"")
    record = read(tmp_path / "x.dcm", (1,))
    assert seen == [(str(tmp_path / "x.dcm"), (1,), None, False, True, None)]
    assert record.attrs["source_format"] == "dicom"
    assert np.dtype(record.attrs["disk_dtype"]) == np.dtype("int16")


def test_every_registered_reader_is_a_native_adapter() -> None:
    assert set(registered_readers()) == set(reader_backend.NATIVE_FORMATS)
    assert tuple(native_readers.NATIVE_READERS) == reader_backend.NATIVE_FORMATS


def test_a_rust_error_is_not_swallowed(tmp_path) -> None:
    path = tmp_path / "broken.nii.gz"
    path.write_bytes(b"not a nifti")
    with pytest.raises((ValueError, OSError)):
        read(path)


@pytest.mark.parametrize("value", ["python", "native", "", "rust"])
def test_a_set_selector_raises_naming_the_retirement(value) -> None:
    with pytest.raises(ValueError, match=r"python reader backend is retired.*Unset SPECTRAMR_READER_BACKEND"):
        reject_retired_selector(reader_backend.ENV_VAR, {reader_backend.ENV_VAR: value})
    reject_retired_selector(reader_backend.ENV_VAR, {})


def test_a_cold_import_with_the_selector_set_raises() -> None:
    import os
    import subprocess
    import sys

    env = {**os.environ, reader_backend.ENV_VAR: "python"}
    done = subprocess.run(
        [sys.executable, "-c", "import spectramr.data.readers"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert done.returncode != 0 and "python reader backend is retired" in done.stderr


def test_a_read_without_the_extension_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match="spectramr_io is not importable"):
        read(_nifti(tmp_path, "v.nii.gz", np.int16))


def test_a_native_reader_that_transposes_is_caught(tmp_path, monkeypatch) -> None:
    path = _nifti(tmp_path, "t.nii.gz", np.int16)
    want = read(path)
    real = native_extension.spectramr_io.read_nifti
    _fake_extension(
        monkeypatch,
        read_nifti=lambda p, s, d: (lambda r: (r[0].T, r[1]))(real(p, s, d)),
        read_nifti_into=None,
    )
    with pytest.raises(AssertionError):
        _same(read(path), want)


@pytest.mark.parametrize("name", ["gone.nii.gz", "gone.h5", "gone.dcm"])
def test_a_missing_file_raises_file_not_found(tmp_path, name) -> None:
    with pytest.raises(FileNotFoundError):
        read(tmp_path / name)


def test_a_stale_build_missing_an_adapter_function_raises(monkeypatch) -> None:
    stub = SimpleNamespace(**dict.fromkeys(native_readers.required_symbols()))
    monkeypatch.setattr(native_extension, "spectramr_io", stub)
    native_extension.extension_for("the file readers", native_readers.required_symbols())
    del stub.read_png
    with pytest.raises(ImportError, match=r"lacks \['read_png'\].*pip install spectramr-io"):
        native_extension.extension_for("the file readers", native_readers.required_symbols())


def test_the_stamp_names_every_format_its_equivalence_and_the_jpeg_bound() -> None:
    stamp = reader_backend.reader_backend_provenance()
    assert stamp["reader_backend"] == "native"
    assert stamp["native_formats"] == sorted(reader_backend.NATIVE_FORMATS)
    assert stamp["equivalence_to_python"]["dicom"] == "differs"
    assert stamp["equivalence_to_python"]["jpeg"] == "allclose"
    assert stamp["native_differences"]["nifti"] == "core/nifti_source.rs"
    assert stamp["native_bounds"] == {"jpeg": "3 grey levels of Pillow's convert('L')"}
    assert "extension_version" in stamp
