"""The values the steps of an analysis exchange."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
import torch
from torch import Tensor

from spectramr.core.native_extension import extension_submodule

__all__ = ["Gradients", "Image", "Pulse", "Sequence", "Streamlines", "Table"]


@dataclass(frozen=True)
class Image:
    """A tensor with the axes of its NIfTI file, ``(X, Y, Z)`` first, and the RAS ``affine``.

    ``tr_s`` is the repetition time of a series and ``reference_s`` the time within a volume that
    every slice was shifted to, when slice timing was corrected. ``header`` holds the reader's
    attributes of a file, empty for a result."""

    data: Tensor
    affine: np.ndarray
    tr_s: float | None = None
    reference_s: float | None = None
    header: Mapping[str, Any] = field(default_factory=dict)

    @cached_property
    def grid(self) -> Any:
        """The ``spectramr_io.spatial.Grid`` of the three spatial axes."""
        library = extension_submodule("an analysis image", "spatial", ("Grid",))
        return library.Grid.from_affine(self.affine, self.data.shape[:3])

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    @property
    def voxel_mm(self) -> tuple[float, float, float]:
        from spectramr.data.nifti_export import zooms_from_affine

        return zooms_from_affine(self.affine)

    @property
    def first(self) -> Tensor:
        """The data with its last axis (time, direction, component) in front, as the library takes it.
        A volume has no such axis and is given as it is."""
        return self.data if self.data.ndim == 3 else self.front.contiguous()

    @property
    def front(self) -> Tensor:
        """:attr:`first` as a view, for a function that arranges its input itself."""
        return self.data.movedim(-1, 0)

    def like(self, data: Tensor, **changes: Any) -> Image:
        """``data`` on this image's grid, with its timing."""
        return replace(self, data=data, header={}, **changes)

    def untimed(self) -> Image:
        """The image without a repetition and reference time: its last axis is no time."""
        return replace(self, tr_s=None, reference_s=None)

    def last(self, data: Tensor, **changes: Any) -> Image:
        """:meth:`like` for data as :attr:`first` gives it."""
        return self.like(data if data.ndim == 3 else data.movedim(0, -1), **changes)


@dataclass(frozen=True)
class Table:
    """Named columns of equal length; a cell is a number, a string or None (``n/a``)."""

    columns: Mapping[str, tuple[Any, ...]]

    @classmethod
    def of(cls, names: Iterable[str], array: Any) -> Table:
        """The columns of a ``(rows, len(names))`` array."""
        rows = np.asarray(array.cpu() if isinstance(array, Tensor) else array, dtype=np.float64)
        return cls({n: tuple(rows[:, i].tolist()) for i, n in enumerate(names)})

    def __len__(self) -> int:
        return len(next(iter(self.columns.values()), ()))

    def text(self, name: str) -> tuple[str, ...]:
        return tuple(f"{v:g}" if isinstance(v, float) else str(v) for v in self._column(name))

    def numbers(self, name: str) -> np.ndarray:
        """Column ``name`` as float64; a cell that is no number raises."""
        cells = self._column(name)
        try:
            return np.asarray([float(v) for v in cells], dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"column {name!r} holds a cell that is not a number") from None

    def matrix(self) -> np.ndarray:
        """Every column as float64, ``(rows, columns)``."""
        return np.stack([self.numbers(n) for n in self.columns], axis=1)

    def _column(self, name: str) -> tuple[Any, ...]:
        if name not in self.columns:
            raise ValueError(f"the table has no column {name!r}; it has {list(self.columns)}")
        return self.columns[name]


@dataclass(frozen=True)
class Gradients:
    """``bvals (N,)`` in s/mm^2 and ``bvecs (N, 3)`` as FSL writes them, along the voxel axes."""

    bvals: np.ndarray
    bvecs: np.ndarray

    def lps(self, grid: Any) -> np.ndarray:
        """The directions in LPS patient axes for a series on ``grid``."""
        library = extension_submodule("an analysis", "diffusion", ("fsl_to_lps",))
        return library.fsl_to_lps(self.bvecs, grid)

    def turned(self, bvecs_lps: np.ndarray, grid: Any) -> Gradients:
        library = extension_submodule("an analysis", "diffusion", ("lps_to_fsl",))
        return Gradients(self.bvals, library.lps_to_fsl(bvecs_lps, grid))


@dataclass(frozen=True)
class Streamlines:
    """``points (P, 3)`` in voxel indices of ``grid`` and the ``lengths (S,)`` that cut them."""

    points: Tensor
    lengths: Tensor
    grid: Any


@dataclass(frozen=True)
class Sequence:
    """A parsed Pulseq file and the device its waveforms are computed on."""

    parsed: Any
    device: Any

    def gradients(self, dt_s: float) -> Tensor:
        """``(n, 3)`` in T/m on a raster of ``dt_s``."""
        return torch.from_numpy(np.asarray(self.parsed.gradients(dt_s))).to(self.device)


@dataclass(frozen=True)
class Pulse:
    """RF samples ``gamma B1 / 2 pi`` in Hz, ``dt_s`` apart."""

    rf_hz: np.ndarray
    dt_s: float
