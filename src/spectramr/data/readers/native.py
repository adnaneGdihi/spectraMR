"""The Rust readers behind ``read()``: one adapter per format, returning the facade's ``RawRecord``.

Each adapter calls the ``spectramr_io`` function of the same name, turns its array into a
tensor with ``as_tensor`` (zero-copy for the Fortran-ordered NIfTI result) and checks the attrs
against the format's declared set (``native_attrs``). A feature the native reader lacks raises;
it never hands back to the library. :data:`NATIVE_FORMATS_TABLE` is the one owner of which
formats run natively, how closely they match the library, and where the differences are declared.
DICOM records differ from the library reader's on purpose: the native reader orders a series by
position along the slice normal (the library reader by ``InstanceNumber``), takes the spacing and
affine from the stacked positions, and adds ``frame``, ``photometric`` and the ``acquisition``
parameters. Its rescale is the retired ``DicomStrategy``'s (a lone tag applied).
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import numpy as np
import torch
from torch import Tensor

from spectramr.core.equivalence import Equivalence
from spectramr.data.readers.native_support import (
    _RAW16,
    _attrs,
    _call,
    _decode,
    _index,
    _native,
    _record,
    _simpleitk_layout,
)
from spectramr.data.readers.native_vendor import (
    read_bruker,
    read_bruker_2dseq,
    read_ge,
    read_parrec,
    read_philips,
)
from spectramr.data.readers.registry import RawRecord, Selector, as_tensor, reject_out

#: The levels a native format may declare; the vocabulary is ``core.equivalence``'s.
EQUIVALENCES: tuple[str, ...] = get_args(Equivalence)


def read_nifti(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A NIfTI or Analyze pair; ``selector.float_dtype`` returns it as ``get_fdata(dtype=...)``.

    ``out`` is Fortran-contiguous (``torch.empty(shape[::-1]).T``), the layout returned without it.
    """
    native, args = _native(), (_index(selector), selector.float_dtype)
    array, meta = _decode(path, out, native.read_nifti, native.read_nifti_into, *args)
    meta.pop("output_dtype", None)  # the array's own dtype; not a header field
    return _record("nifti", array, meta, out)


def read_dicom(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A DICOM file or series; ``selector.float_dtype`` returns every sample in that float and
    ``selector.key`` names one volume of a folder that holds several (``dicom_volumes``)."""
    native, args = _native(), (_index(selector), selector.float_dtype, False, True, selector.key)
    if out is not None:
        meta = _call(native.read_dicom_into, path, out.numpy(), *args)
        return _record("dicom", None, meta, out)
    array, meta = _call(native.read_dicom, path, *args)
    return _record("dicom", array, meta, None)


def read_hdf5(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    native = _native()
    if out is not None:
        meta = _call(native.read_hdf5_into, path, selector.key, out.numpy(), _index(selector))
        return _record("hdf5", None, meta, out)
    array, meta = _call(native.read_hdf5, path, selector.key, _index(selector))
    return _record("hdf5", array, meta, None)


def read_npy(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.npy``; ``selector.key`` is unused."""
    native = _native()
    if out is not None:
        meta = _call(native.read_npy_into, path, None, out.numpy(), _index(selector))
        return _record("npy", None, meta, out)
    array, meta = _call(native.read_npy, path, None, _index(selector))
    return _record("npy", array, meta, None)


def read_npz(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """One member of a ``.npz``, named by ``selector.key``."""
    native = _native()
    if out is not None:
        meta = _call(native.read_npy_into, path, selector.key, out.numpy(), _index(selector))
        return _record("npz", None, meta, out)
    array, meta = _call(native.read_npy, path, selector.key, _index(selector))
    return _record("npz", array, meta, None)


def read_metaimage(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.mha`` or ``.mhd`` volume, in the SimpleITK layout (see ``_simpleitk_layout``)."""
    native = _native()
    return _simpleitk_layout(
        "metaimage", path, selector, out, native.read_metaimage, native.read_metaimage_into
    )


def read_nrrd(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.nrrd`` or ``.nhdr`` volume, in the SimpleITK layout (see ``_simpleitk_layout``)."""
    native = _native()
    return _simpleitk_layout("nrrd", path, selector, out, native.read_nrrd, native.read_nrrd_into)


def read_gipl(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.gipl`` or ``.gipl.gz`` volume, in the SimpleITK layout (see ``_simpleitk_layout``)."""
    native = _native()
    return _simpleitk_layout("gipl", path, selector, out, native.read_gipl, native.read_gipl_into)


def read_png(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A PNG as stored, or Pillow's ``convert("L")`` of any kind when ``selector.mode`` is ``"L"``."""
    reject_out("png", out)
    array, meta = _call(_native().read_png, path, _index(selector), selector.mode)
    return _record("png", array, meta, None)


def read_jpeg(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A JPEG as stored, or Pillow's ``convert("L")`` when ``selector.mode`` is ``"L"`` (a bound, not bits)."""
    reject_out("jpeg", out)
    array, meta = _call(_native().read_jpeg, path, _index(selector), selector.mode)
    return _record("jpeg", array, meta, None)


def read_ismrmrd(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """The imaging acquisitions of group ``selector.key``, plus ``selector.include`` categories."""
    native, include = _native(), list(selector.include)
    if out is not None:
        meta = _call(
            native.read_ismrmrd_into, path, selector.key, out.numpy(), _index(selector), include
        )
        return _record("ismrmrd", None, meta, out)
    array, meta = _call(native.read_ismrmrd, path, selector.key, _index(selector), include)
    return _record("ismrmrd", array, meta, None)


def read_twix(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """The measurement named by ``selector.key`` (an index string; the last one when None)."""
    native = _native()
    if out is not None:
        meta = _call(native.read_twix_into, path, selector.key, out.numpy(), _index(selector))
        return _record("twix", None, meta, out)
    array, meta = _call(native.read_twix, path, selector.key, _index(selector))
    return _record("twix", array, meta, None)


def read_cfl(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A BART pair; the array (and ``out``) is F-contiguous in BART's logical order."""
    native = _native()
    array, meta = _decode(path, out, native.read_cfl, native.read_cfl_into, _index(selector))
    return _record("cfl", array, meta, out)


def read_mat(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """One MATLAB variable named by ``selector.key`` (``"var/field"`` for a 1x1 struct field).

    v5 keeps MATLAB's axes (as scipy); v7.3 has the HDF5 dataspace's, C order (as h5py's ``[()]``).
    ``out`` is F-contiguous in the variable's shape.
    """
    native, args = _native(), (selector.key, _index(selector))
    array, meta = _decode(path, out, native.read_mat, native.read_mat_into, *args)
    meta = {**meta, "mat_format": meta["source_format"]}
    return _record("mat", array, meta, out)


def read_pt(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.pt`` tensor (``selector.key`` a ``/``-path, None for the root tensor).

    float16 and bfloat16 come back as their raw 16-bit words; the record's tensor is the same
    bits viewed as that dtype, so no value is converted. ``out`` is filled through the same view.
    """
    native = _native()
    if out is not None:
        raw16 = out.dtype in _RAW16.values()
        buf = out.view(torch.int16).numpy().view(np.uint16) if raw16 else out.numpy()
        meta = _call(native.read_pt_into, path, selector.key, buf, _index(selector))
        return _record("pt", None, meta, out)
    array, meta = _call(native.read_pt, path, selector.key, _index(selector))
    tensor = as_tensor(array)
    if meta.get("torch_dtype") in _RAW16:
        tensor = tensor.view(_RAW16[meta["torch_dtype"]])
    return RawRecord(array=tensor, attrs=_attrs(meta, "pt"))


#: Extension functions called straight from data modules, outside the adapters and the header
#: probes: ``.pt`` entries, FreeSurfer, GIFTI and CIFTI surface files and the NEX shift store.
#: ``test_every_native_call_is_declared`` scans ``src`` for a call named in no guard.
DIRECT_SYMBOLS: tuple[str, ...] = (
    "list_dicom", "list_pt", "map_pt", "map_pt_dict", "read_cifti", "read_dicom_volumes",
    "read_gifti", "read_morph_data", "read_pt_dict", "read_pt_meta", "read_shift_groups",
    "write_shift_groups",
)  # fmt: skip


def required_symbols() -> tuple[str, ...]:
    """Every extension function the adapters, the header probes and the direct callers use."""
    from spectramr.data.readers.headers import HEADER_SYMBOLS

    called = {*HEADER_SYMBOLS, *DIRECT_SYMBOLS} | {
        name
        for fmt in NATIVE_FORMATS_TABLE.values()
        for name in re.findall(r"(?:\bnative|_native\(\))\.(read_\w+)", inspect.getsource(fmt.read))
    }
    return tuple(sorted(called))


@dataclass(frozen=True)
class NativeFormat:
    """One native reader: its adapter, its equivalence to the library, and where it differs."""

    read: Callable[[Path, Selector, Tensor | None], RawRecord]
    equivalence: Equivalence
    #: The Rust module whose ``//!`` doc lists each difference from the library reader.
    differences: str
    #: The tolerance of an ``allclose`` format, stamped into provenance.
    bound: str = ""

    def __post_init__(self) -> None:
        if self.equivalence not in EQUIVALENCES:
            raise ValueError(
                f"unknown equivalence {self.equivalence!r}; expected one of {list(EQUIVALENCES)}"
            )


#: Reader name -> native format. A new format is one entry here and its attrs in ``native_attrs``.
NATIVE_FORMATS_TABLE: dict[str, NativeFormat] = {
    "nifti": NativeFormat(read_nifti, "bitwise", "core/nifti_source.rs"),
    # Slice order along the normal (not InstanceNumber), LPS affine (not a spacing diagonal),
    # metadata, and a multi-frame file's (1, F, H, W) shape differ from pydicom (core/dicom_plan.rs).
    "dicom": NativeFormat(read_dicom, "differs", "core/dicom_plan.rs"),
    "hdf5": NativeFormat(read_hdf5, "bitwise", "core/hdf5_source.rs"),
    "npy": NativeFormat(read_npy, "bitwise", "core/npy.rs"),
    "npz": NativeFormat(read_npz, "bitwise", "core/npy.rs"),
    "png": NativeFormat(read_png, "bitwise", "core/png_read.rs"),
    # jpeg-decoder's IDCT and colour conversion are not libjpeg-turbo's (pinned in core/jpeg_read.rs).
    "jpeg": NativeFormat(
        read_jpeg, "allclose", "core/jpeg_read.rs", bound="3 grey levels of Pillow's convert('L')"
    ),
    # Imaging rows only, cropped by discard_pre/post.
    "ismrmrd": NativeFormat(read_ismrmrd, "bitwise", "core/ismrmrd.rs"),
    "twix": NativeFormat(read_twix, "bitwise", "core/twix.rs"),
    "pt": NativeFormat(read_pt, "bitwise", "core/pt_read.rs"),
    "cfl": NativeFormat(read_cfl, "bitwise", "core/cfl.rs"),
    # Bitwise to scipy (v5) and h5py's [()] (v7.3, dataspace axes); see core/mat.rs.
    "mat": NativeFormat(read_mat, "bitwise", "core/mat.rs"),
    # Data bitwise to SimpleITK; the affine within 1e-9, in LPS (an RAS NRRD is converted here).
    "metaimage": NativeFormat(read_metaimage, "bitwise", "core/metaimage.rs"),
    # A 4-D (DWI) file is (list, z, y, x) here; SimpleITK puts the list axis last.
    "nrrd": NativeFormat(read_nrrd, "bitwise", "core/nrrd.rs"),
    "gipl": NativeFormat(read_gipl, "bitwise", "core/gipl.rs"),
    # Raw files as stored, tested on synthetic files only: no vendor library here to compare with.
    "bruker": NativeFormat(read_bruker, "differs", "core/bruker.rs"),
    "bruker_2dseq": NativeFormat(read_bruker_2dseq, "differs", "core/bruker_image.rs"),
    "philips": NativeFormat(read_philips, "differs", "core/philips.rs"),
    "parrec": NativeFormat(read_parrec, "differs", "core/parrec.rs"),
    "ge": NativeFormat(read_ge, "differs", "core/ge.rs"),
}

#: Reader name -> native adapter, derived from the table.
NATIVE_READERS: dict[str, Callable[[Path, Selector, Tensor | None], RawRecord]] = {
    name: fmt.read for name, fmt in NATIVE_FORMATS_TABLE.items()
}

__all__ = [
    "DIRECT_SYMBOLS",
    "EQUIVALENCES",
    "NATIVE_FORMATS_TABLE",
    "NATIVE_READERS",
    "NativeFormat",
    "read_dicom",
    "read_gipl",
    "read_hdf5",
    "read_metaimage",
    "read_nifti",
    "read_nrrd",
    "required_symbols",
]
