"""The file readers are ``spectramr_io``'s; the python reader backend is retired.

``SPECTRAMR_READER_BACKEND`` used to select between the Rust readers and h5py, nibabel, pydicom
and SimpleITK. It is gone, and a set value raises at import rather than being ignored: a launch
script that still pins ``python`` would otherwise believe it read through the libraries.
"""

from __future__ import annotations

from typing import Any

from spectramr.core import native_extension
from spectramr.core.env import reject_retired_selector
from spectramr.core.env_names import SPECTRAMR_READER_BACKEND
from spectramr.data.readers.native import NATIVE_FORMATS_TABLE, NATIVE_READERS, required_symbols

ENV_VAR = SPECTRAMR_READER_BACKEND
#: Reader names with a Rust implementation: every registered reader.
NATIVE_FORMATS = tuple(NATIVE_READERS)


reject_retired_selector(ENV_VAR)
native_extension.extension_for("the file readers", required_symbols())


def reader_backend_provenance() -> dict[str, Any]:
    """The readers and, per format, its equivalence to the library oracle and where it differs."""
    formats = sorted(NATIVE_FORMATS)
    return {
        "reader_backend": "native",
        "native_formats": formats,
        "equivalence_to_python": {f: NATIVE_FORMATS_TABLE[f].equivalence for f in formats},
        "native_differences": {f: NATIVE_FORMATS_TABLE[f].differences for f in formats},
        "native_bounds": {f: b for f in formats if (b := NATIVE_FORMATS_TABLE[f].bound)},
        "extension_version": native_extension.extension_version(),
    }


__all__ = [
    "NATIVE_FORMATS",
    "NATIVE_READERS",
    "reader_backend_provenance",
]
