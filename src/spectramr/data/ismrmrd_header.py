"""The one owner of ISMRMRD XML header parsing: ``spectramr_io.ismrmrd_header``.

Every call site reads the header through :func:`read_ismrmrd_header` and states its own
tolerance: a tolerant site catches ``ValueError`` and keeps its empty result, a strict one lets
it propagate. There is no Python parser behind this; a build of the extension without the
binding raises ``ImportError`` here, at import.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr.core.native_extension import extension_for

_EXT = extension_for("ISMRMRD header parsing", ("ismrmrd_header",))

__all__ = ["first", "header_text", "read_ismrmrd_header"]


def header_text(raw: Any) -> str:
    """The XML text of a header stored as ``str``, bytes or a one-element h5py array."""
    if isinstance(raw, np.ndarray):
        raw = raw.reshape(-1)[0] if raw.size else b""
    if isinstance(raw, bytes | bytearray):
        return bytes(raw).decode("utf-8", "replace")
    return str(raw)


def read_ismrmrd_header(raw: Any, encoding: int = 0) -> dict[str, Any]:
    """The header fields of ``<encoding>`` number ``encoding``; absent elements are ``None``.

    Raises:
        ValueError: malformed XML, a root that is not ``ismrmrdHeader``, a value that is not a
            number, or an ``encoding`` past the last.
    """
    return _EXT.ismrmrd_header(header_text(raw), encoding)


def first(values: Sequence[float] | None) -> float | None:
    """The first of a repeated numeric tag (multi-echo TE), or ``None`` when absent."""
    return values[0] if values else None
