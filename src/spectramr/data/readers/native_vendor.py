"""The adapters of the vendor formats: Bruker ParaVision, Philips and GE raw data, and the images of
Bruker (``2dseq``) and Philips (PAR/REC).

A raw reader returns complex64 ``[line, channel, sample]`` in stored order, as the TWIX and ISMRMRD
readers do; :mod:`spectramr.data.scan_import.raw` sorts it into k-space. An image reader returns float32 in
the file's units (``selector.float_dtype``) with an LPS affine. A variant the library does not read
raises its own error, which names it. No scanner's own file has been read with any of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import Tensor

from spectramr.data.readers.native_support import _call, _index, _native, _record
from spectramr.data.readers.registry import RawRecord, Selector, reject_out

__all__ = ["read_bruker", "read_bruker_2dseq", "read_ge", "read_parrec", "read_philips"]


def _raw(name: str, path: Path, out: Tensor | None, *args: Any) -> RawRecord:
    """``read_<name>(path, *key, index)``, or its ``_into`` sibling, which takes ``out`` before the index."""
    native = _native()
    if out is None:
        array, meta = _call(getattr(native, f"read_{name}"), path, *args)
        return _record(name, array, meta, None)
    into = getattr(native, f"read_{name}_into")
    return _record(name, None, _call(into, path, *args[:-1], out.numpy(), args[-1]), out)


def read_bruker(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ParaVision ``fid`` or ``rawdata.*``, or the experiment folder with ``selector.key`` naming one."""
    return _raw("bruker", path, out, selector.key, _index(selector))


def read_philips(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A ``.list``/``.data`` pair; ``selector.key`` is the vector type (``STD`` when None)."""
    return _raw("philips", path, out, selector.key, _index(selector))


def read_ge(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """A P-file (``P12345.7``)."""
    return _raw("ge", path, out, _index(selector))


def read_bruker_2dseq(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """``[x, y, frame]`` or ``[x, y, z, frame]``."""
    reject_out("bruker_2dseq", out)
    native, float_dtype = _native(), selector.float_dtype or "float32"
    array, meta = _call(native.read_bruker_2dseq, path, _index(selector), True, float_dtype)
    return _record("bruker_2dseq", array, meta, None)


def read_parrec(path: Path, selector: Selector, out: Tensor | None) -> RawRecord:
    """``[x, y, slice, volume]`` in the console's values (``scaling="dv"``)."""
    reject_out("parrec", out)
    native, float_dtype = _native(), selector.float_dtype or "float32"
    array, meta = _call(native.read_parrec, path, _index(selector), True, float_dtype)
    return _record("parrec", array, meta, None)
