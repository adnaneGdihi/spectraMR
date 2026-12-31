"""``WriterService``, the one owner of writing an array, image or volume to a file: native
encoders, one per format, no backend selector. The format is the path's suffix; an unknown suffix
or format raises listing the valid ones. Rendering (windowing, colormaps, grids) and geometry stay
with the callers; axis layout is a closed ``VolumeLayout``.

Every write is published atomically by the native writer (``core/publish.rs``: temp
sibling keeping the suffix, fsync, rename, removed on failure); nothing else publishes. A
``VolumeLayout`` is a numpy view the writer borrows, never a copy, bar the one case ``.npy``
needs it (a slice-last view that is Fortran- but not C-contiguous). ``cast`` runs in
Rust (``py/writers_cast.rs``): it refuses an undeclared dtype and a NaN bound for an integer one.
"""

from __future__ import annotations

import os
import typing
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Any

import numpy as np

from spectramr.config.schemas.data.outputs import OutputDtype
from spectramr.core.native_extension import extension_submodule
from spectramr.data.plane._native import native
from spectramr.data.plane.writers import encoders
from spectramr.data.plane.writers.registry import encoder_for, writer_formats
from spectramr.data.plane_spec.rules import rule

PathLike = str | os.PathLike[str]

# Longest suffix first, so ``.nii.gz`` is not read as ``.gz``.
_SUFFIX_FORMATS: dict[str, str] = {
    ".nii.gz": "nifti_gz",
    ".nii": "nifti",
    ".png": "png",
    ".h5": "h5",
    ".npy": "npy",
    ".npz": "npz",
}
_ARRAY_FORMATS = frozenset({"h5", "npy", "npz"})

#: The on-disk dtypes ``data.modes.infer.output.multi_channel.channels[].dtype`` offers.
OUTPUT_DTYPES: dict[str, np.dtype] = {name: np.dtype(name) for name in typing.get_args(OutputDtype)}

#: The PNG mode each accepted ``(dtype, channels)`` implies, as Pillow and the native encoder read it.
_PNG_MODES: dict[tuple[str, int], str] = {
    ("uint8", 1): "L",
    ("uint8", 3): "RGB",
    ("uint8", 4): "RGBA",
    ("uint16", 1): "I;16",
}


class VolumeLayout(StrEnum):
    """How the caller's axes map to the file's; anything else is not a layout."""

    AS_GIVEN = "as_given"  # the array's axes are the file's axes
    SLICE_LAST = "slice_last"  # (S, H, W) -> (H, W, S); the affine's columns follow
    CHANNEL_LAST = "channel_last"  # (C, H, W) -> (H, W, C); the affine is kept as given


def format_for(path: PathLike) -> str:
    """The writer format a path's suffix names; raises listing the suffixes there are."""
    name = os.fspath(path)
    lowered = name.lower()
    for suffix, fmt in _SUFFIX_FORMATS.items():
        if lowered.endswith(suffix):
            return fmt
    raise ValueError(f"{name!r}: no writer for this suffix; known: {sorted(_SUFFIX_FORMATS)}")


def _require(fmt: str, allowed: frozenset[str] | set[str], method: str) -> str:
    if fmt not in allowed:
        raise ValueError(f"{method} writes {sorted(allowed)}, not {fmt!r}")
    return fmt


def _array_payload(array: np.ndarray, affine: np.ndarray, zooms, units) -> dict[str, np.ndarray]:
    # h5 and npy carry no geometry; a header field the caller set would be lost, so refuse it.
    if zooms is not None or units is not None:
        raise ValueError("zooms and units are NIfTI header fields; h5 and npy have no header")
    return {"data": array}


#: What a NaN does in a cast to an integer dtype; Rust reads it and serves ``raise`` only.
CAST_NAN = rule("writer.cast_nan").value


def _slice_last(array: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moved = affine.copy()
    moved[:, :3] = affine[:, [1, 2, 0]]
    return np.transpose(array, (1, 2, 0)), moved


_ARRANGE: dict[VolumeLayout, Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = {
    VolumeLayout.AS_GIVEN: lambda a, aff: (a, aff),
    VolumeLayout.SLICE_LAST: _slice_last,
    VolumeLayout.CHANNEL_LAST: lambda a, aff: (np.moveaxis(a, 0, -1), aff),
}


def _nifti_payload(array: np.ndarray, affine: np.ndarray, zooms, units) -> dict[str, Any]:
    return {"array": array, "affine": affine, "zooms": zooms, "units": units}


_VOLUME_PAYLOADS: dict[str, Callable[..., Any]] = {
    "nifti": _nifti_payload,
    "nifti_gz": _nifti_payload,
    "h5": _array_payload,
    "npy": _array_payload,
}
_VOLUME_FORMATS = frozenset(_VOLUME_PAYLOADS)
_NIFTI_FORMATS = frozenset({"nifti", "nifti_gz"})


class WriterService:
    """Encode natively and publish atomically. Synchronous."""

    backend = "native"

    @staticmethod
    def cast(
        array: np.ndarray, dtype: str, *, scale: float | None = None, offset: float | None = None
    ) -> np.ndarray:
        """Apply a declared output dtype: floats cast, integers round half to even then clip.

        A NaN bound for an integer dtype raises, not numpy's undefined 0.
        """
        return native.cast_output(
            np.asarray(array), dtype, scale=scale, offset=offset, nan=CAST_NAN
        )

    def _publish(self, path: PathLike, fmt: str, payload: Any, **options: Any) -> None:
        encoder_for(fmt)(os.fspath(path), payload, **options)
        native.reader_cache_invalidate(os.fspath(path))  # a rewritten file must not serve old blocks

    def write_volume(
        self,
        path: PathLike,
        array: np.ndarray,
        affine: np.ndarray | None = None,
        *,
        layout: VolumeLayout = VolumeLayout.AS_GIVEN,
        zooms: tuple[float, ...] | None = None,
        units: str | None = None,
    ) -> None:
        """Write a volume as NIfTI, h5 (dataset ``data``) or npy; the array's dtype is kept."""
        fmt = _require(format_for(path), _VOLUME_FORMATS, "write_volume")
        geometry = np.eye(4) if affine is None else np.asarray(affine, dtype=np.float64)
        layout = VolumeLayout(layout)
        arranged, geometry = _ARRANGE[layout](np.asarray(array), geometry)
        flags = arranged.flags
        if (
            fmt == "npy"
            and layout is VolumeLayout.SLICE_LAST
            and flags.f_contiguous
            and not flags.c_contiguous
        ):
            arranged = np.ascontiguousarray(arranged)  # the .npy header is C-order
        payload = _VOLUME_PAYLOADS[fmt](arranged, geometry, zooms, units)
        self._publish(path, fmt, payload)

    def write_arrays(
        self, path: PathLike, arrays: Mapping[str, np.ndarray], *, compressed: bool = True
    ) -> None:
        """Write named arrays as h5 datasets, an npz archive or one npy array.

        ``compressed`` picks ``numpy.savez_compressed`` (default) or ``numpy.savez`` bytes; it
        exists for npz only.
        """
        fmt = _require(format_for(path), _ARRAY_FORMATS, "write_arrays")
        payload = {key: np.asarray(value) for key, value in arrays.items()}
        if fmt != "npz" and not compressed:
            raise ValueError(f"compressed=False is an npz option; {fmt!r} has none")
        self._publish(path, fmt, payload, **({"compressed": compressed} if fmt == "npz" else {}))

    def write_channel_volume(self, path: PathLike, array: np.ndarray, affine: np.ndarray) -> None:
        """Write a ``(C, X, Y, Z)`` array as the torchio-style image NIfTI (``Image.save``).

        One channel is stored ``(X, Y, Z)``, more as a vector intent ``(X, Y, Z, 1, C)``; qform
        code 1, sform code 0. ``.hdr``/``.img`` write a ``Nifti1Pair``; a gzipped pair raises.
        """
        array = np.asarray(array)
        if array.ndim != 4:
            raise ValueError(f"expected a (C, X, Y, Z) array, got shape {array.shape}")
        pair = os.fspath(path).lower().endswith((".hdr", ".img"))
        fmt = (
            "nifti" if pair else _require(format_for(path), _NIFTI_FORMATS, "write_channel_volume")
        )
        channels = array.shape[0]
        data = array[0] if channels == 1 else np.transpose(array[np.newaxis], (2, 3, 4, 0, 1))
        payload = _nifti_payload(data, np.asarray(affine, dtype=np.float64), None, None)
        payload["header"] = {"recipe": "scanner", "vector": channels > 1, "pair": pair}
        self._publish(path, fmt, payload)

    @staticmethod
    def write_lossless_webp(
        path: PathLike, array: np.ndarray, *, max_size: tuple[int, int] | None = None
    ) -> None:
        """Write a uint8 ``(H, W[, 1|3|4])`` array as lossless WebP: decodes to ``array`` exactly.

        ``max_size`` ``(width, height)`` first shrinks it as Pillow's ``Image.thumbnail`` does.
        Not a Rust plane-table format, so it calls ``write_webp`` directly.
        """
        name = os.fspath(path)
        if not name.lower().endswith(".webp"):
            raise ValueError(f"{name!r}: write_lossless_webp writes .webp files only")
        array = np.asarray(array)
        if array.dtype != np.uint8:
            raise ValueError(f"WebP takes uint8 pixels, got {array.dtype}")
        array = np.ascontiguousarray(array)
        if max_size is not None:
            array = native.thumbnail_u8(array, *max_size)
        native.write_webp(name, array, lossless=True)

    @staticmethod
    def write_payload(path: PathLike, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Write a dict of tensors and plain values as ``torch.save`` does; returns the stamp.

        Not a Rust plane-table format, so it calls ``write_pt`` directly. Device tensors are
        copied to the host and strided ones written contiguous (both named in the stamp).
        """
        name = os.fspath(path)
        if not name.lower().endswith(".pt"):
            raise ValueError(f"{name!r}: write_payload writes .pt files only")
        return native.write_pt(name, dict(payload))

    @staticmethod
    def write_dicom_series(
        folder: PathLike, array: np.ndarray, affine: np.ndarray, **attributes: Any
    ) -> dict[str, Any]:
        """Write a ``(slice, row, column)`` volume as a DICOM series; returns the writer's report.

        ``affine`` maps ``(row, column, slice)`` to LPS mm. Not a Rust plane-table format, so it
        calls ``spectramr_io.write.write_dicom``, whose options ``attributes`` are.
        """
        writer = extension_submodule("DICOM output", "write", ("write_dicom",))
        return dict(writer.write_dicom(os.fspath(folder), array, affine, **attributes))

    def write_image(self, path: PathLike, array: np.ndarray, *, mode: str | None = None) -> None:
        """Write a uint8/uint16 ``(H, W[, C])`` array as PNG; ``mode``, if given, must match it."""
        _require(format_for(path), {"png"}, "write_image")
        array = np.asarray(array)
        channels = array.shape[2] if array.ndim == 3 else 1
        implied = _PNG_MODES.get((str(array.dtype), channels)) if array.ndim in (2, 3) else None
        if implied is None:
            raise ValueError(
                f"PNG takes (H, W[, C]) arrays in {sorted(_PNG_MODES)}; got "
                f"{array.dtype} {array.shape} (no implicit cast: render to uint8/uint16 first)"
            )
        if mode is not None and mode != implied:
            raise ValueError(f"declared PNG mode {mode!r} but the array encodes as {implied!r}")
        self._publish(path, "png", array)

    def write_image_grid(self, path: PathLike, tensor: Any, **grid: Any) -> None:
        """``torchvision.utils.save_image`` semantics; ``grid`` goes to ``make_grid``."""
        _require(format_for(path), {"png"}, "write_image_grid")
        self._publish(path, "png_grid", tensor, **grid)


#: The run's one instance.
WRITER = WriterService()


def writer_backend_provenance() -> dict[str, Any]:
    """The backend ``WRITER`` encodes with, its encoder settings and the formats it writes."""
    return {
        "writer_backend": WRITER.backend,
        "native_formats": list(writer_formats()),
        "nifti_gzip_level": encoders.NIFTI_GZIP_LEVEL,
        "nifti_gzip_threads": encoders.NIFTI_GZIP_THREADS,
        "png_compression": encoders.PNG_COMPRESSION,
        "png_filter": encoders.PNG_FILTER,
    }


__all__ = [
    "OUTPUT_DTYPES",
    "WRITER",
    "VolumeLayout",
    "WriterService",
    "format_for",
    "writer_backend_provenance",
]
