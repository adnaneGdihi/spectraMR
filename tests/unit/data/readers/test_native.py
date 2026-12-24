"""The native adapters: the one format table, attrs checks and the raw 16-bit ``.pt`` view."""

from __future__ import annotations

import typing
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.core import native_extension
from spectramr.core.equivalence import Equivalence
from spectramr.data.readers import native
from spectramr.data.readers.registry import Selector, registered_readers


@pytest.fixture
def fake_native(monkeypatch):
    def install(**functions):
        monkeypatch.setattr(native_extension, "spectramr_io", SimpleNamespace(**functions))

    return install


def test_the_table_is_the_one_owner_of_the_native_readers() -> None:
    assert tuple(native.NATIVE_READERS) == tuple(native.NATIVE_FORMATS_TABLE)
    assert set(native.NATIVE_FORMATS_TABLE) <= set(registered_readers())
    for name, fmt in native.NATIVE_FORMATS_TABLE.items():
        assert fmt.read is native.NATIVE_READERS[name]
        assert fmt.equivalence in typing.get_args(Equivalence)
        assert fmt.differences.startswith("core/") and fmt.differences.endswith(".rs")


def test_dicom_differs_and_mat_and_png_are_bitwise() -> None:
    assert native.NATIVE_FORMATS_TABLE["dicom"].equivalence == "differs"
    for name in ("mat", "png"):
        fmt = native.NATIVE_FORMATS_TABLE[name]
        assert fmt.equivalence == "bitwise"


def test_jpeg_declares_its_bound_and_no_other_format_does() -> None:
    bounded = {n: f.bound for n, f in native.NATIVE_FORMATS_TABLE.items() if f.bound}
    assert bounded == {"jpeg": "3 grey levels of Pillow's convert('L')"}
    assert native.NATIVE_FORMATS_TABLE["jpeg"].equivalence == "allclose"


@pytest.mark.parametrize("value", ["bit-exact", "close"])
def test_an_equivalence_outside_the_oracle_levels_raises(value) -> None:
    with pytest.raises(ValueError, match=f"unknown equivalence '{value}'"):
        native.NativeFormat(native.read_png, value, "core/png_read.rs")  # type: ignore[arg-type]


def test_an_undeclared_attr_from_the_extension_raises(fake_native, tmp_path) -> None:
    fake_native(read_png=lambda path, index, mode: (np.zeros((2, 2), np.uint8), {"sneaky": 1}))
    (tmp_path / "x.png").write_bytes(b"")
    with pytest.raises(ValueError, match=r"png reader returned undeclared attrs \['sneaky'\]"):
        native.read_png(tmp_path / "x.png", Selector(), None)


def test_pt_raw_sixteen_bit_words_come_back_as_the_declared_dtype(fake_native, tmp_path) -> None:
    bits = np.array([[0x3F80, 0x4000]], dtype=np.uint16)  # 1.0 and 2.0 as bfloat16
    attrs = {"source_format": "torch_pt", "torch_dtype": "bfloat16", "raw_bits": True}
    fake_native(read_pt=lambda path, key, index: (bits, attrs))
    (tmp_path / "t.pt").write_bytes(b"")
    record = native.read_pt(tmp_path / "t.pt", Selector(key="w"), None)
    assert record.array.dtype == torch.bfloat16
    assert torch.equal(record.array.view(torch.int16), torch.from_numpy(bits.view(np.int16)))
    assert record.attrs["source_format"] == "pt"


def test_pt_out_is_filled_through_the_raw_view(fake_native, tmp_path) -> None:
    seen = {}

    def read_pt_into(path, key, buf, index):
        seen["dtype"] = buf.dtype
        buf[...] = 0x3F80
        return {"torch_dtype": "float16", "raw_bits": True}

    fake_native(read_pt_into=read_pt_into)
    (tmp_path / "t.pt").write_bytes(b"")
    out = torch.zeros(3, dtype=torch.float16)
    record = native.read_pt(tmp_path / "t.pt", Selector(key="w"), out)
    assert seen["dtype"] == np.uint16 and record.array is out
    assert torch.equal(out.view(torch.int16), torch.full((3,), 0x3F80, dtype=torch.int16))


def test_ismrmrd_passes_the_include_categories(fake_native, tmp_path) -> None:
    seen = {}

    def read_ismrmrd(path, group, index, include):
        seen.update(group=group, include=include)
        return np.zeros((1, 1, 1), np.complex64), {"xml": "<x/>"}

    fake_native(read_ismrmrd=read_ismrmrd)
    (tmp_path / "a.h5").write_bytes(b"")
    native.read_ismrmrd(tmp_path / "a.h5", Selector(key="dataset", include=("noise",)), None)
    assert seen == {"group": "dataset", "include": ["noise"]}


#: The six readers that decode into a caller buffer in the layout the out-less read returns.
_INTO = ("read_nifti_into", "read_cfl_into", "read_mat_into", "read_metaimage_into",
         "read_nrrd_into", "read_gipl_into")  # fmt: skip


def _like(array: torch.Tensor) -> torch.Tensor:
    """An empty tensor with ``array``'s shape, dtype and strides (C or Fortran order)."""
    return torch.empty_strided(array.shape, array.stride(), dtype=array.dtype)


def test_each_into_reader_fills_the_caller_buffer(tmp_path, monkeypatch) -> None:
    import SimpleITK as sitk  # noqa: N813
    import spectramr_io
    from scipy import io as scipy_io

    from spectramr.data.readers import read
    from tests.unit.data.readers._native_fixtures import CountingExtension

    vol = np.random.default_rng(0).standard_normal((4, 5, 6)).astype(np.float32)
    spectramr_io.save(str(tmp_path / "v.nii"), vol, affine=np.eye(4))
    cfl = (np.arange(6) + 1j * np.arange(6)).astype(np.complex64)
    (tmp_path / "b.hdr").write_text("# Dimensions\n2 3\n")
    cfl.tofile(tmp_path / "b.cfl")
    scipy_io.savemat(tmp_path / "m.mat", {"img": np.arange(6.0).reshape(2, 3)})
    image = sitk.GetImageFromArray(vol)
    for suffix in ("mha", "nrrd", "gipl"):
        sitk.WriteImage(image, str(tmp_path / f"v.{suffix}"))
    cases = [("v.nii", None), ("b.cfl", None), ("m.mat", Selector(key="img")),
             ("v.mha", None), ("v.nrrd", None), ("v.gipl", (2,))]  # fmt: skip
    spy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", spy)
    for name, selector in cases:
        want = read(tmp_path / name, selector)
        out = _like(want.array)
        got = read(tmp_path / name, selector, out=out)
        assert got.array is out and torch.equal(out, want.array), name
        assert got.attrs.keys() == want.attrs.keys(), name
    assert {n: spy.calls.get(n) for n in _INTO} == dict.fromkeys(_INTO, 1)


def test_an_into_buffer_of_the_wrong_layout_raises(tmp_path) -> None:
    import spectramr_io

    from spectramr.data.readers import read

    spectramr_io.save(str(tmp_path / "v.nii"), np.zeros((2, 3, 4), np.float32), affine=np.eye(4))
    with pytest.raises(ValueError, match="Fortran-contiguous"):
        read(tmp_path / "v.nii", out=torch.empty(2, 3, 4))


def test_every_exported_name_resolves():
    assert len(set(native.__all__)) == len(native.__all__)
    assert all(hasattr(native, name) for name in native.__all__)


def test_the_pt_entry_readers_are_required_symbols() -> None:
    assert {"list_pt", "map_pt", "read_pt_meta"} <= set(native.required_symbols())
