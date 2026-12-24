"""``Image``, ``ScalarImage`` and ``LabelMap`` over the Rust ``ImageCore``.

The constructor, the lazy file read and ``repr`` live here (torchio's signature, verbatim);
the data, affine and geometry live in the core. NIfTI files are read
with the owner's reader (``data/encodings.py``) until the plane's readers take over.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from spectramr.data.encodings import read_nifti, read_nifti_geometry, write_nifti
from spectramr.data.plane._native import native
from spectramr.data.plane.constants import (
    IMAGE_TYPES,
    INTENSITY,
    LABEL,
    PATH,
    PROTECTED_KEYS,
    STEM,
    TYPE,
)

TypePath = str | Path


def _stem(path: Path | list[Path]) -> str:
    first = path[0] if isinstance(path, list) else path
    return first.name.removesuffix(".gz").rsplit(".", 1)[0] if "." in first.name else first.name


class Image(native.ImageCore):
    """A 4-D ``(C, X, Y, Z)`` tensor with an affine, read lazily from ``path`` if given."""

    def __init__(
        self,
        path: TypePath | Sequence[TypePath] | None = None,
        type: str | None = None,
        tensor: torch.Tensor | np.ndarray | None = None,
        affine: torch.Tensor | np.ndarray | None = None,
        check_nans: bool = False,
        reader: Callable[[TypePath], tuple[torch.Tensor, np.ndarray]] = read_nifti,
        verify_path: bool = True,
        **kwargs: object,
    ):
        if type not in IMAGE_TYPES:
            raise ValueError(f"image type must be one of {IMAGE_TYPES}, got {type!r}")
        if path is None and tensor is None:
            raise ValueError("A value for path or tensor must be given")
        for key in PROTECTED_KEYS:
            if key in kwargs:
                raise ValueError(f'Key "{key}" is reserved. Use a different one')
        self.check_nans = check_nans
        self.reader = reader
        super().__init__(**kwargs)
        self.path = self._parse_path(path, verify_path)
        self[PATH] = "" if self.path is None else str(self.path)
        self[STEM] = "" if self.path is None else _stem(self.path)
        self[TYPE] = type
        if tensor is not None:
            self.set_data(tensor)
            self.affine = affine
        elif affine is not None:
            raise ValueError("an affine without a tensor would be overwritten by the file's")

    @staticmethod
    def _parse_path(path, verify: bool):
        if path is None:
            return None
        if isinstance(path, dict):
            raise TypeError("The path argument cannot be a dictionary")
        items = [path] if isinstance(path, (str, Path)) else list(path)
        parsed = [Path(p).expanduser() for p in items]
        for p in parsed:
            if verify and not p.is_file():
                raise FileNotFoundError(f'File not found: "{p}"')
        return parsed[0] if isinstance(path, (str, Path)) else parsed

    def _paths(self) -> list[Path]:
        if self.path is None:
            raise RuntimeError("Image path is not available")
        return self.path if isinstance(self.path, list) else [self.path]

    def _header_only(self) -> bool:
        """True when shape and affine can come from one NIfTI header without reading voxels."""
        return self.reader is read_nifti and len(self._paths()) == 1

    def _lazy_affine(self) -> np.ndarray:
        if self._header_only():
            return read_nifti_geometry(self._paths()[0])[1]
        self.load()
        return self["affine"]

    def _lazy_shape(self) -> tuple[int, int, int, int]:
        if self._header_only():
            return read_nifti_geometry(self._paths()[0])[0]
        self.load()
        return tuple(self.data.shape)

    def __repr__(self) -> str:
        parts = [
            f"shape: {self.shape}",
            f"spacing: {self.spacing}",
            f"orientation: {self.orientation_str}+",
        ]
        parts.append(f"dtype: {self.data.type()}" if self.is_loaded else f'path: "{self.path}"')
        return f"{type(self).__name__}({'; '.join(parts)})"

    def load(self) -> None:
        if self.is_loaded:
            return
        tensors, affine = [], None
        for p in self._paths():
            t, a = self.reader(p)
            if affine is None:
                affine = a
            elif not np.array_equal(affine, a):
                warnings.warn(
                    f"Files have different affine matrices: {p}", RuntimeWarning, stacklevel=2
                )
            if tensors and t.shape[1:] != tensors[0].shape[1:]:
                raise RuntimeError(f"Files shape do not match: {tensors[0].shape} and {t.shape}")
            if isinstance(t, np.ndarray) and t.dtype == np.uint16:
                t = t.astype(np.int32)
            tensors.append(torch.as_tensor(t))
        self.set_data(tensors[0] if len(tensors) == 1 else torch.cat(tensors))
        self.affine = affine

    def save(self, path: TypePath, squeeze: bool | None = None) -> None:
        """Write NIfTI via nibabel; ``squeeze`` is accepted for torchio's signature and unused."""
        write_nifti(self.data, self.affine, path)

    def unload(self) -> None:
        if not self.is_loaded:
            raise RuntimeError("Image cannot be unloaded as it has not been loaded yet")
        if self.path is None:
            raise RuntimeError("Cannot unload image as no path is available to load it again")
        self["data"] = None
        self["affine"] = None
        self._loaded = False


class ScalarImage(Image):
    """An intensity image; its type is always ``INTENSITY``."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("type", INTENSITY) != INTENSITY:
            raise ValueError("Type of ScalarImage is always INTENSITY")
        kwargs["type"] = INTENSITY
        super().__init__(*args, **kwargs)


class LabelMap(Image):
    """A label image; its type is always ``LABEL``."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("type", LABEL) != LABEL:
            raise ValueError("Type of LabelMap is always LABEL")
        kwargs["type"] = LABEL
        super().__init__(*args, **kwargs)


native._plane_bind(ScalarImage)
