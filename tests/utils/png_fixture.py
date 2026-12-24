"""PNG fixtures and read-back for the tests, through spectramr_io (no Pillow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

spectramr_io = pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")


def write_png(path: str | Path, array: np.ndarray) -> None:
    """Write a uint8/uint16 ``(H, W)`` or ``(H, W, C)`` array as a PNG."""
    spectramr_io.write_png(str(path), np.ascontiguousarray(array))


def read_png(path: str | Path, mode: str | None = None) -> np.ndarray:
    """The pixels as stored (palettes expanded), or ``mode="L"`` for the 8-bit luma."""
    return np.asarray(spectramr_io.read_png(str(path), mode=mode)[0])


def png_mode(path: str | Path) -> str:
    """The Pillow mode name of the stored pixels: ``L``, ``I;16``, ``LA``, ``RGB`` or ``RGBA``."""
    a = read_png(path)
    channels = 1 if a.ndim == 2 else a.shape[2]
    if channels == 1:
        return "L" if a.dtype == np.uint8 else "I;16"
    return {2: "LA", 3: "RGB", 4: "RGBA"}[channels]


def png_size(path: str | Path) -> tuple[int, int]:
    """``(width, height)``, as ``PIL.Image.size`` reports it."""
    a = read_png(path)
    return int(a.shape[1]), int(a.shape[0])


class PngPixels:
    """The decoded PNG with the few attributes the tests read; a stand-in for ``PIL.Image.open``."""

    def __init__(self, path: str | Path, array: np.ndarray | None = None) -> None:
        self._array = read_png(path) if array is None else array
        self._path = path

    @property
    def mode(self) -> str:
        return png_mode(self._path) if self._path else "L"

    @property
    def size(self) -> tuple[int, int]:
        return int(self._array.shape[1]), int(self._array.shape[0])

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    def __array__(self, dtype=None, copy=None):
        return self._array if dtype is None else self._array.astype(dtype)

    def convert(self, mode: str) -> PngPixels:
        """Only ``"L"``: the 8-bit luma, as spectramr_io decodes it."""
        if mode != "L":
            raise ValueError(f"only mode 'L' is supported, got {mode!r}")
        return PngPixels(self._path, read_png(self._path, "L"))

    def __enter__(self) -> PngPixels:
        return self

    def __exit__(self, *exc) -> None:
        return None


def open_png(path: str | Path) -> PngPixels:
    return PngPixels(path)
