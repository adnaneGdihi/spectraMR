"""Each native format through the production ``read()``, with the Rust function observed to fire."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest
import torch

from spectramr.core import native_extension
from spectramr.data.readers import Selector, read
from spectramr.data.readers.native_attrs import DECLARED
from tests.unit.data.readers._native_fixtures import (
    CountingExtension,
)
from tests.utils.h5py_oracle import h5py
from tests.utils.nibabel_oracle import nib
from tests.utils.png_fixture import write_png
from tests.utils.scipy_io_oracle import require_scipy_io
from tests.utils.sitk_oracle import require_sitk

sitk = require_sitk()

pytestmark = pytest.mark.differential


@pytest.fixture
def counted(monkeypatch):
    """The native backend with the extension wrapped; ``counted.calls`` names every Rust call."""
    proxy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", proxy)
    return proxy


def test_npy_reaches_rust_and_equals_numpy(tmp_path, counted) -> None:
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.save(tmp_path / "a.npy", arr)
    record = read(tmp_path / "a.npy", (1,))
    assert counted.calls == {"read_npy": 1}
    assert torch.equal(record.array, torch.from_numpy(arr[1]))
    assert record.attrs["source_format"] == "npy"


def test_npy_into_fills_the_caller_buffer(tmp_path, counted) -> None:
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.save(tmp_path / "a.npy", arr)
    out = torch.zeros(2, 3, 4)
    record = read(tmp_path / "a.npy", out=out)
    assert counted.calls == {"read_npy_into": 1} and record.array is out
    assert torch.equal(out, torch.from_numpy(arr))


def test_npz_member_is_selected_by_key(tmp_path, counted) -> None:
    x, y = np.arange(6, dtype=np.int16), np.ones((2, 2))
    np.savez(tmp_path / "b.npz", x=x, y=y)
    record = read(tmp_path / "b.npz", Selector(key="x"))
    assert counted.calls == {"read_npy": 1}
    assert torch.equal(record.array, torch.from_numpy(x)) and record.attrs["key"] == "x"


def test_png_reaches_rust_and_equals_pillow(tmp_path, counted) -> None:
    rgb = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    write_png(tmp_path / "c.png", rgb)
    record = read(tmp_path / "c.png")
    assert counted.calls == {"read_png": 1}
    assert torch.equal(record.array, torch.from_numpy(rgb))


def test_png_refuses_a_caller_buffer(tmp_path, counted) -> None:
    write_png(tmp_path / "c.png", np.zeros((3, 4), np.uint8))
    with pytest.raises(ValueError, match="cannot decode into a caller buffer"):
        read(tmp_path / "c.png", out=torch.zeros(3, 4, dtype=torch.uint8))


def test_pt_bfloat16_comes_back_as_the_same_bits(tmp_path, counted) -> None:
    value = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    torch.save({"w": value, "b": torch.ones(2)}, tmp_path / "t.pt")
    record = read(tmp_path / "t.pt", Selector(key="w"))
    assert counted.calls == {"read_pt": 1} and record.array.dtype == torch.bfloat16
    assert torch.equal(record.array.view(torch.int16), value.view(torch.int16))


def test_pt_into_a_bfloat16_buffer(tmp_path, counted) -> None:
    value = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    torch.save(value, tmp_path / "t.pt")
    out = torch.zeros(2, 3, dtype=torch.bfloat16)
    read(tmp_path / "t.pt", out=out)
    assert counted.calls == {"read_pt_into": 1}
    assert torch.equal(out.view(torch.int16), value.view(torch.int16))


def test_twix_measurement_reaches_rust_and_equals_the_lines(tmp_path, counted) -> None:
    from spectramr_io.testing import twix as synth
    lines = [synth.imaging(2, 8, seed=10), synth.imaging(2, 8, seed=11)]
    synth.write_twix(tmp_path / "m.dat", [[*lines, synth.Line(flags=("acqend",))]], vd=True)
    record = read(tmp_path / "m.dat", Selector(key="0"))
    assert counted.calls == {"read_twix": 1} and record.attrs["format"] == "VD/VE"
    want = torch.from_numpy(np.stack([line.data for line in lines]))
    assert torch.equal(record.array, want)
    out = torch.zeros(2, 2, 8, dtype=torch.complex64)
    read(tmp_path / "m.dat", out=out)
    assert counted.calls["read_twix_into"] == 1 and torch.equal(out, want)


def test_dicom_series_reaches_rust(tmp_path, counted) -> None:
    from spectramr_io.testing import dicom
    folder = tmp_path / "series"
    dicom.stack(folder)
    native_record = read(folder)
    assert counted.calls == {"read_dicom": 1}
    assert native_record.attrs["frame"] == "LPS"


def test_dicom_series_into_a_caller_buffer(tmp_path, counted) -> None:
    from spectramr_io.testing import dicom
    folder = tmp_path / "series"
    dicom.stack(folder)
    want = read(folder).array
    out = torch.zeros(tuple(want.shape), dtype=want.dtype)
    counted.calls.clear()
    read(folder, Selector(index=(slice(1, 3),)), out=out[:2])
    assert counted.calls == {"read_dicom_into": 1}
    assert torch.equal(out[:2], want[1:3])


def test_ismrmrd_reaches_rust_and_keeps_the_include_categories(tmp_path, counted) -> None:
    from spectramr_io.testing import ismrmrd
    cal, noise = ismrmrd.CAL, ismrmrd.NOISE
    rows = [((), 2, 2), ((cal,), 2, 2), ((noise,), 2, 2)]
    heads, data, traj = ismrmrd.acquisitions(rows=rows)
    path = ismrmrd.write(tmp_path / "acq.h5", heads, data, traj)
    imaging = read(path)
    # The ISMRMRD sniff lists the file through the probes; the read is one call.
    reads = {k: v for k, v in counted.calls.items() if k.startswith("read_")}
    assert reads == {"read_ismrmrd": 1} and imaging.attrs["source_format"] == "ismrmrd"
    assert tuple(imaging.array.shape) == (1, 3, 20)
    both = read(path, Selector(include=("calibration", "noise")))
    assert tuple(both.array.shape) == (3, 3, 20)
    assert counted.calls["read_ismrmrd"] == 2


def test_ismrmrd_into_and_unknown_include(tmp_path, counted) -> None:
    from spectramr_io.testing import ismrmrd
    heads, data, traj = ismrmrd.acquisitions(rows=[((), 2, 2), ((ismrmrd.CAL,), 2, 2)])
    path = ismrmrd.write(tmp_path / "acq.h5", heads, data, traj)
    out = torch.zeros(1, 3, 20, dtype=torch.complex64)
    read(path, out=out)
    assert {k: v for k, v in counted.calls.items() if k.startswith("read_")} == {
        "read_ismrmrd_into": 1
    }
    with pytest.raises((ValueError, NotImplementedError), match="unknown ISMRMRD include"):
        read(path, Selector(include=("bogus",)))


def test_a_corrupt_native_file_raises_and_is_not_handed_to_the_library(tmp_path, counted) -> None:
    (tmp_path / "bad.npy").write_bytes(b"not a numpy file at all")
    with pytest.raises((ValueError, OSError, NotImplementedError)):
        read(tmp_path / "bad.npy")
    assert counted.calls == {"read_npy": 1}


def _bart_pair(base, arr) -> None:
    dims = list(arr.shape) + [1] * (16 - arr.ndim)
    base.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, dims)) + "\n")
    np.asarray(arr, dtype="<c8").ravel(order="F").tofile(base.with_suffix(".cfl"))


def _mat_v73(path, arrays: dict) -> None:
    """A MATLAB 7.3 file: HDF5 stores each array transposed, as MATLAB's column-major order reads it."""
    head = b"MATLAB 7.3 MAT-file, Platform: test, synthetic".ljust(116) + b"\0" * 8 + b"\x00\x01IM"
    with h5py.File(path, "w", userblock_size=512) as f:
        for name, arr in arrays.items():
            f.create_dataset(name, data=arr.T)
    with open(path, "r+b") as fh:
        fh.write(head)


def test_bart_cfl_reaches_rust_and_is_the_logical_array(tmp_path, counted) -> None:
    arr = (np.arange(24) + 1j * np.arange(24)[::-1]).astype(np.complex64).reshape(2, 3, 4)
    _bart_pair(tmp_path / "k", arr)
    record = read(tmp_path / "k.cfl")
    assert counted.calls == {"read_cfl": 1}
    assert record.attrs["source_format"] == "cfl" and record.attrs["bart_dims"][:3] == (2, 3, 4)
    # BART's header always lists 16 dims; the trailing singletons are the only difference.
    assert np.array_equal(record.array.numpy().reshape(arr.shape), arr)


@pytest.mark.differential
def test_mat_v5_reaches_rust_and_equals_loadmat(tmp_path, counted) -> None:
    scipy_io = require_scipy_io()

    img = np.arange(12, dtype=np.float64).reshape(3, 4)
    kb = np.array([[7.5]])
    scipy_io.savemat(tmp_path / "v5.mat", {"img": img, "D": {"kb": kb}})
    record = read(tmp_path / "v5.mat", Selector(key="img"))
    assert counted.calls == {"read_mat": 1}
    assert record.attrs["source_format"] == "mat" and record.attrs["mat_format"] == "mat_v5"
    assert np.array_equal(record.array.numpy(), img)
    assert float(read(tmp_path / "v5.mat", Selector(key="D/kb")).array) == 7.5


@pytest.mark.differential
def test_mat_v73_reaches_rust_in_the_h5py_axis_order(tmp_path, counted) -> None:
    img = np.arange(6, dtype=np.float64).reshape(2, 3)
    _mat_v73(tmp_path / "v73.mat", {"img": img})
    record = read(tmp_path / "v73.mat", Selector(key="img"))
    assert counted.calls == {"read_mat": 1}
    assert record.attrs["mat_format"] == "mat_v73"
    with h5py.File(tmp_path / "v73.mat", "r") as f:
        assert np.array_equal(record.array.numpy(), f["img"][()])
    assert record.array.shape == (3, 2) and np.array_equal(record.array.numpy(), img.T)


def _oblique_image() -> sitk.Image:
    """A float32 volume with an oblique direction, anisotropic spacing and a non-zero origin."""
    image = sitk.GetImageFromArray(
        np.random.default_rng(0).standard_normal((4, 5, 6)).astype(np.float32)
    )
    angle, tilt = np.deg2rad(30.0), np.deg2rad(20.0)
    rz = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    image.SetDirection(tuple((rz @ rx).ravel()))
    image.SetSpacing((0.5, 0.7, 2.0))
    image.SetOrigin((1.0, -2.0, 3.0))
    return image


def _lps_affine(image: sitk.Image) -> np.ndarray:
    """The ITK (LPS) affine, computed as the python SimpleITK reader computes it."""
    affine = np.eye(4)
    direction = np.array(image.GetDirection()).reshape(3, 3)
    affine[:3, :3] = direction * np.array(image.GetSpacing())
    affine[:3, 3] = image.GetOrigin()
    return affine


def _nrrd_as_ras(path) -> None:
    """Rewrite an LPS NRRD header as the same volume declared in RAS (x and y negated)."""
    head, sep, body = path.read_bytes().partition(b"\n\n")
    lines = head.decode("latin-1").replace("left-posterior-superior", "right-anterior-superior")
    out = []
    for line in lines.split("\n"):
        if line.startswith(("space directions:", "space origin:")):
            key, _, vectors = line.partition(": ")
            flipped = []
            for vec in vectors.split(") ("):
                parts = [float(v) for v in vec.strip("()").split(",")]
                parts[0], parts[1] = -parts[0], -parts[1]
                flipped.append("(" + ",".join(repr(v) for v in parts) + ")")
            line = key + ": " + " ".join(flipped)
        out.append(line)
    path.write_bytes(("\n".join(out)).encode("latin-1") + sep + body)


@pytest.mark.parametrize(
    ("name", "reader"),
    [("v.mha", "read_metaimage"), ("v.mhd", "read_metaimage"), ("v.nrrd", "read_nrrd")],
)  # fmt: skip
def test_metaimage_and_nrrd_reach_rust_and_equal_simpleitk(tmp_path, counted, name, reader) -> None:
    sitk.WriteImage(_oblique_image(), str(tmp_path / name))
    direct = sitk.ReadImage(str(tmp_path / name))
    record = read(tmp_path / name)
    assert counted.calls == {reader: 1}
    assert record.attrs["axis_order"] == "zyx" and record.attrs["shape_on_disk"] == (4, 5, 6)
    # An NRRD spacing is the norm of its space direction: equal to ~1 ulp, not bitwise.
    assert np.allclose(record.attrs["spacing"], (0.5, 0.7, 2.0), rtol=0, atol=1e-12)
    assert torch.equal(record.array, torch.from_numpy(sitk.GetArrayFromImage(direct).copy()))
    assert np.allclose(record.attrs["affine"], _lps_affine(direct), rtol=0, atol=1e-9)
    assert record.attrs["affine_frame"] == "LPS"


def test_detached_nhdr_ending_at_eof_is_read_natively(tmp_path, counted) -> None:
    # SimpleITK writes a detached header with no closing blank line, which the NRRD format allows.
    sitk.WriteImage(_oblique_image(), str(tmp_path / "v.nhdr"))
    want = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "v.nhdr")))
    assert not (tmp_path / "v.nhdr").read_bytes().endswith(b"\n\n")
    record = read(tmp_path / "v.nhdr")
    assert counted.calls == {"read_nrrd": 1}
    assert torch.equal(record.array, torch.from_numpy(want.copy()))
    # The same header closed with its blank line, beside the same data file.
    (tmp_path / "closed.nhdr").write_bytes((tmp_path / "v.nhdr").read_bytes() + b"\n")
    record = read(tmp_path / "closed.nhdr")
    assert torch.equal(record.array, torch.from_numpy(want.copy()))


def test_metaimage_selects_one_z_plane(tmp_path, counted) -> None:
    sitk.WriteImage(_oblique_image(), str(tmp_path / "v.mha"))
    want = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "v.mha")))
    record = read(tmp_path / "v.mha", (2,))
    assert counted.calls == {"read_metaimage": 1}
    assert torch.equal(record.array, torch.from_numpy(want[2].copy()))


def test_nrrd_declared_ras_is_converted_to_lps_as_simpleitk_does(tmp_path, counted):
    sitk.WriteImage(_oblique_image(), str(tmp_path / "lps.nrrd"))
    ras = tmp_path / "ras.nrrd"
    ras.write_bytes((tmp_path / "lps.nrrd").read_bytes())
    _nrrd_as_ras(ras)
    record = read(ras)
    assert counted.calls == {"read_nrrd": 1}
    assert record.attrs["affine_frame"] == "LPS"
    image = sitk.ReadImage(str(ras))
    assert np.allclose(record.attrs["affine"], _lps_affine(image), atol=1e-9)
    assert np.allclose(record.attrs["origin"], image.GetOrigin(), atol=1e-12)


@pytest.mark.parametrize("name", ["v.mha", "v.nrrd", "ras.nrrd"])
def test_metaimage_and_nrrd_equal_simpleitk(tmp_path, counted, name) -> None:
    sitk.WriteImage(_oblique_image(), str(tmp_path / "v.mha"))
    sitk.WriteImage(_oblique_image(), str(tmp_path / "v.nrrd"))
    (tmp_path / "ras.nrrd").write_bytes((tmp_path / "v.nrrd").read_bytes())
    _nrrd_as_ras(tmp_path / "ras.nrrd")
    native_rec = read(tmp_path / name)
    image = sitk.ReadImage(str(tmp_path / name))
    want = sitk.GetArrayFromImage(image)
    assert torch.equal(native_rec.array, torch.from_numpy(want))
    assert native_rec.attrs["disk_dtype"] == want.dtype
    assert np.allclose(native_rec.attrs["affine"], _lps_affine(image), atol=1e-9)


def test_nrrd_attrs_are_the_declared_set(tmp_path, counted) -> None:
    sitk.WriteImage(_oblique_image(), str(tmp_path / "v.nrrd"))
    native_rec = read(tmp_path / "v.nrrd")
    assert {"affine_frame", "affine_axes", "origin", "origin_declared", "encoding", "nrrd_version"} <= set(
        native_rec.attrs
    )
    assert native_rec.attrs["source_format"] == "nrrd"
    assert set(native_rec.attrs) <= DECLARED["nrrd"]


def test_nifti_complex_reaches_rust_and_equals_nibabel(tmp_path, counted) -> None:
    data = (np.arange(24) + 1j * np.arange(24)[::-1]).astype(np.complex64).reshape(2, 3, 4)
    path = tmp_path / "c.nii"
    nib.Nifti1Image(data, np.eye(4)).to_filename(path)
    want = np.asarray(nib.load(str(path), mmap=False).dataobj)
    record = read(path)
    assert counted.calls == {"read_nifti": 1}
    assert record.array.dtype == torch.complex64
    assert torch.equal(record.array, torch.from_numpy(want))


def test_scaled_complex128_reaches_rust_and_equals_the_nibabel_proxy(tmp_path, counted) -> None:
    data = (np.arange(24) + 1j * np.arange(24)[::-1]).astype(np.complex128).reshape(2, 3, 4)
    path = tmp_path / "s.nii"
    nib.Nifti1Image(data, np.eye(4)).to_filename(path)
    raw = bytearray(path.read_bytes())
    raw[112:116] = np.float32(2.0).tobytes()  # scl_slope
    raw[116:120] = np.float32(0.5).tobytes()  # scl_inter
    path.write_bytes(bytes(raw))
    want = np.asarray(nib.load(str(path), mmap=False).dataobj)
    record = read(path)
    assert counted.calls == {"read_nifti": 1}
    assert record.array.dtype == torch.complex128 and record.attrs["scaling_applied"] is True
    assert torch.equal(record.array, torch.from_numpy(want))


def test_nifti_header_fields_equal_nibabels(tmp_path, counted) -> None:
    img = nib.Nifti1Image(np.arange(48, dtype=np.float32).reshape(2, 3, 4, 2), np.eye(4))
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_dim_info(freq=0, phase=1, slice=2)
    img.header.set_intent("t test", (3.0,), name="T1")
    img.header.set_slice_duration(0.1)
    img.header["slice_code"] = 2
    img.header["slice_start"], img.header["slice_end"] = 1, 3
    img.header.set_qform(np.diag([2.0, 2.0, 2.0, 1.0]), code=1)
    img.header.set_sform(np.diag([2.0, 2.0, 2.0, 1.0]), code=2)
    img.header.extensions.append(nib.nifti1.Nifti1Extension("comment", b"hello"))
    path = tmp_path / "h.nii"
    img.to_filename(path)
    native_rec = read(path)
    assert counted.calls == {"read_nifti": 1}
    header = nib.load(str(path)).header
    assert set(native_rec.attrs) == DECLARED["nifti"]
    assert native_rec.attrs["intent_code"] == int(header["intent_code"])
    assert native_rec.attrs["intent_name"] == "T1"
    assert native_rec.attrs["dim_info"] == (0, 1, 2)
    assert native_rec.attrs["slice_code"] == 2
    assert (native_rec.attrs["slice_start"], native_rec.attrs["slice_end"]) == (1, 3)
    assert native_rec.attrs["qform_code"] == int(header["qform_code"])
    assert native_rec.attrs["sform_code"] == int(header["sform_code"])
    assert native_rec.attrs["tr"] == float(header["pixdim"][4])
    assert native_rec.attrs["slice_duration"] == pytest.approx(0.1)
    ((code, size),) = native_rec.attrs["extensions"]
    assert code == 6 and size >= 8 + len(b"hello")  # NIfTI comment; esize pads to 16 bytes
    assert native_rec.attrs["xyzt_units"] == ("mm", "sec")


def test_deflated_npz_selection_streams_through_read(tmp_path, counted) -> None:
    arr = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    np.savez_compressed(tmp_path / "d.npz", vol=arr, other=np.zeros(2))
    record = read(tmp_path / "d.npz", Selector(key="vol", index=(Ellipsis, 2)))
    assert counted.calls == {"read_npy": 1}
    assert torch.equal(record.array, torch.from_numpy(arr[..., 2].copy()))
    out = torch.zeros(3, 4, 5)
    read(tmp_path / "d.npz", Selector(key="vol"), out=out)
    assert counted.calls == {"read_npy": 1, "read_npy_into": 1}
    assert torch.equal(out, torch.from_numpy(arr))


def test_deflated_pt_storage_is_read_in_full(tmp_path, counted) -> None:
    value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.save(value, tmp_path / "s.pt")
    with (
        zipfile.ZipFile(tmp_path / "s.pt") as src,
        zipfile.ZipFile(tmp_path / "d.pt", "w", zipfile.ZIP_DEFLATED) as dst,
    ):
        for info in src.infolist():
            dst.writestr(info.filename, src.read(info.filename))
    record = read(tmp_path / "d.pt")
    assert counted.calls == {"read_pt": 1}
    assert torch.equal(record.array, value)
