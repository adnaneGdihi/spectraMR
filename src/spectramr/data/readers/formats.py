"""The reader table: every format ``read()`` serves, with its extensions and content tests.

Each reader is the ``spectramr_io`` adapter of ``native.py``; this module adds how a file is
recognised (extension, magic bytes, ISMRMRD structure) and which formats have a header-only
path. An ISMRMRD container is claimed by content ahead of the ``.h5`` extension, which belongs
to the hdf5 reader.
"""

from __future__ import annotations

import functools
import os
import stat
from pathlib import Path

import numpy as np

from spectramr.data.readers import headers, native
from spectramr.data.readers.dicom_volumes import dicom_places
from spectramr.data.readers.records import Place
from spectramr.data.readers.registry import register_reader

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_NIFTI1_MAGICS = (b"n+1\x00", b"ni1\x00")
_NIFTI2_MAGICS = (b"n+2\x00", b"ni2\x00")
_HDF5_SUFFIXES = (".h5", ".hdf5", ".mrd")
_PREAMBLE = 128


def _is_dicom_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        fh.seek(_PREAMBLE)
        return fh.read(4) == b"DICM"


def sniff_dicom(path: Path) -> bool:
    if path.is_dir():
        return any(_is_dicom_file(f) for f in sorted(path.iterdir()))
    return _is_dicom_file(path)


def sniff_hdf5(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        return fh.read(8) == HDF5_SIGNATURE


def sniff_nifti(path: Path) -> bool:
    """An uncompressed single-file NIfTI-1 or -2 by its magic bytes."""
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        head = fh.read(540)
    return head[344:348] in _NIFTI1_MAGICS or head[4:8] in _NIFTI2_MAGICS


def nifti_places(path: Path) -> dict[str | None, Place | None]:
    header = headers.nifti_header(path)[0]
    return {None: (tuple(header.shape), np.asarray(header.affine, dtype=np.float64))}


def sniff_nrrd(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        return fh.read(4) == b"NRRD"


def sniff_bruker(path: Path) -> bool:
    """A ParaVision experiment folder (it holds ``acqp``), its ``fid`` or its ``rawdata.*``."""
    if path.is_dir():
        return (path / "acqp").is_file()
    return path.name == "fid" or path.name.startswith("rawdata.")


def sniff_bruker_2dseq(path: Path) -> bool:
    return path.name == "2dseq"


def is_ismrmrd_container(path: Path) -> bool:
    """True for an HDF5 file holding a group (or the root) with both ``data`` and ``xml``.

    Dispatch is by structure, not by the group's name. Any failure to open the file means it is
    not an ISMRMRD container.
    """
    if path.suffix.lower() not in _HDF5_SUFFIXES:
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    try:
        return _sniff(str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    except Exception:  # not cached: a transient open failure is retried on the next read
        return False


@functools.lru_cache(maxsize=65536)
def _sniff(path: str, ino: int, mtime_ns: int, size: int) -> bool:
    """The structure walk, cached per file version because every read of an .h5 path asks."""
    has = native._native().hdf5_contains
    for name, kind, _, _ in headers.hdf5_rows(Path(path)):
        if kind == "group" and has(path, f"{name}/data") and has(path, f"{name}/xml"):
            return True
    return has(path, "data") and has(path, "xml")


register_reader(
    "dicom",
    extensions=(".dcm", ".dicom"),
    sniff=sniff_dicom,
    takes_float_dtype=True,
    places=dicom_places,
)(native.read_dicom)
register_reader(
    "hdf5",
    extensions=(".h5", ".hdf5", ".mrd"),
    sniff=sniff_hdf5,
    headers=headers.hdf5_headers,
)(native.read_hdf5)
register_reader("npy", extensions=(".npy",))(native.read_npy)
register_reader("npz", extensions=(".npz",))(native.read_npz)
register_reader("png", extensions=(".png",), takes_mode=True)(native.read_png)
register_reader("jpeg", extensions=(".jpg", ".jpeg"), takes_mode=True)(native.read_jpeg)
register_reader("twix", extensions=(".dat",))(native.read_twix)
register_reader("pt", extensions=(".pt", ".pth"))(native.read_pt)
register_reader("ismrmrd", claims=is_ismrmrd_container, takes_include=True)(native.read_ismrmrd)
register_reader("cfl", extensions=(".cfl",))(native.read_cfl)
register_reader("mat", extensions=(".mat",))(native.read_mat)
register_reader(
    "nifti",
    extensions=(".nii", ".nii.gz", ".hdr"),
    sniff=sniff_nifti,
    headers=headers.nifti_header,
    takes_float_dtype=True,
    places=nifti_places,
)(native.read_nifti)
register_reader("metaimage", extensions=(".mha", ".mhd"))(native.read_metaimage)
register_reader("nrrd", extensions=(".nrrd", ".nhdr"), sniff=sniff_nrrd)(native.read_nrrd)
register_reader("gipl", extensions=(".gipl", ".gipl.gz"))(native.read_gipl)
register_reader("bruker", sniff=sniff_bruker)(native.read_bruker)
register_reader("bruker_2dseq", sniff=sniff_bruker_2dseq, takes_float_dtype=True)(
    native.read_bruker_2dseq
)
register_reader("philips", extensions=(".list", ".data"))(native.read_philips)
register_reader("parrec", extensions=(".par", ".rec"), takes_float_dtype=True)(native.read_parrec)
register_reader("ge", extensions=(".7",))(native.read_ge)

__all__ = ["is_ismrmrd_container"]
