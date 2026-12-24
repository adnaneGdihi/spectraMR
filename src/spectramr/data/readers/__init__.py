"""File readers: ``read(path, selector=None, *, out=None) -> RawRecord`` over registered formats.

Every reader is a thin adapter over ``spectramr_io`` (``native.py``); no format is parsed in
Python and nothing falls back to a library. A record holds the array as the extension returned it,
in on-disk axis order, plus the affine, spacing, on-disk dtype, scaling and source format in
``attrs``.

A reader is found by extension, then by content sniffing; an unknown format raises with the
list of registered readers (``formats.py``). ``SPECTRAMR_READER_BACKEND`` is retired and raises
when set (``reader_backend.py``).

Where the native readers stand (2026-12). Measured, one machine, thread count not controlled for
DICOM: HDF5 gzip layouts per slice (column-gzip 150 -> 85 ms, slice-gzip 10.2 -> 5.6 ms) and DICOM
series (50-126 ms -> 2.5-21 ms) are faster; a contiguous HDF5 slice is slower (0.86 -> 0.99 ms).
NIfTI is wired with no figure quoted here. PNG and TWIX are wired with no measurement at all, and
MetaImage/NRRD throughput is not claimed. JPEG is within 3 grey levels of Pillow, not faster on
RGB. DICOM and MAT differ from their libraries (``NATIVE_FORMATS_TABLE``).
"""

from spectramr.data.readers import formats, reader_backend
from spectramr.data.readers.registry import (
    ArrayHeader,
    RawRecord,
    Selector,
    read,
    read_headers,
    register_reader,
    registered_readers,
    resolve_reader,
)

__all__ = [
    "ArrayHeader",
    "RawRecord",
    "Selector",
    "formats",
    "read",
    "read_headers",
    "reader_backend",
    "register_reader",
    "registered_readers",
    "resolve_reader",
]
