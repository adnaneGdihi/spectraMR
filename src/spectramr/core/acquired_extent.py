"""Where the acquired slice sits inside a sample, so a digital twin sees whole acquisitions only.

The data layer stamps every subject of a twin arm with its acquired extent: the offset of
the acquisition in the subject's grid and its native size, ``(ox, oy, oz, nx, ny, nz)`` in
TorchIO's spatial order. Zero-padding moves the offset; a patch sampler records the patch
start under ``location``. From the two, :func:`acquired_region` gives the region of the
acquisition inside the tensor the twin receives. The twin owns the verdict on that region:
it refuses a crop or a window, refuses a batch whose samples sit at different regions, and
runs a padded slice at its native size.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "ACQUIRED_EXTENT_KEY",
    "PATCH_LOCATION_KEY",
    "AcquiredRegion",
    "acquired_region",
    "extent_stamp",
]

#: Subject and batch key of the stamp: ``(ox, oy, oz, nx, ny, nz)``, int64.
ACQUIRED_EXTENT_KEY = "acquired_extent"
#: TorchIO's patch key (``torchio.LOCATION``): ``(i0, j0, k0, i1, j1, k1)`` of the patch.
PATCH_LOCATION_KEY = "location"


@dataclass(frozen=True)
class AcquiredRegion:
    """The acquisition inside a twin input of in-plane size ``input_size``.

    ``offset`` may be negative and ``offset + size`` may exceed ``input_size``: the input
    is then a crop or a window of the acquisition, which the twin refuses.
    """

    offset: tuple[int, int]
    size: tuple[int, int]
    input_size: tuple[int, int]

    @property
    def is_whole_input(self) -> bool:
        return self.offset == (0, 0) and self.size == self.input_size

    @property
    def is_inside_input(self) -> bool:
        return all(
            o >= 0 and o + n <= i
            for o, n, i in zip(self.offset, self.size, self.input_size, strict=True)
        )


def extent_stamp(offset: tuple[int, ...], size: tuple[int, ...]) -> torch.Tensor:
    """The stamp tensor for an acquisition of ``size`` at ``offset`` (3-D, TorchIO order)."""
    if len(offset) != 3 or len(size) != 3:
        raise ValueError(f"an extent stamp is 3-D; got offset={offset}, size={size}")
    return torch.tensor([*offset, *size], dtype=torch.int64)


def _rows(value: Any, name: str) -> torch.Tensor:
    rows = torch.as_tensor(value).to(device="cpu", dtype=torch.int64)
    if rows.ndim == 1:
        rows = rows.unsqueeze(0)
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError(f"batch[{name!r}] must be (B, 6); got shape {tuple(rows.shape)}")
    return rows


def acquired_region(batch: Any, input_size: tuple[int, int]) -> tuple[AcquiredRegion, ...] | None:
    """Per sample, the acquisition's region in a twin input of in-plane size ``input_size``.

    ``None`` when ``batch`` is not a loader batch (a direct call with tensors only).

    Raises:
        ValueError: A loader batch carries no stamp, so whether the twin sees a whole
            acquisition is unknown.
    """
    if not isinstance(batch, Mapping):
        return None
    if ACQUIRED_EXTENT_KEY not in batch:
        raise ValueError(
            f"the batch carries no {ACQUIRED_EXTENT_KEY!r} stamp, so the twin cannot tell a "
            "whole acquisition from a crop; twin arms are stamped by the TorchIO transform "
            "chain (data/plane/project/acquired_extent.py)"
        )
    # Loader-side CPU tensors: reading them does not synchronise the device.
    extent = _rows(batch[ACQUIRED_EXTENT_KEY], ACQUIRED_EXTENT_KEY)
    start = torch.zeros_like(extent[:, :3])
    if PATCH_LOCATION_KEY in batch:
        location = _rows(batch[PATCH_LOCATION_KEY], PATCH_LOCATION_KEY)
        if location.shape[0] != extent.shape[0]:
            raise ValueError(
                f"batch has {location.shape[0]} patch locations for {extent.shape[0]} stamps"
            )
        start = location[:, :3]
    rows = torch.cat([extent[:, :2] - start[:, :2], extent[:, 3:5]], dim=1).tolist()
    size = (int(input_size[0]), int(input_size[1]))
    return tuple(AcquiredRegion((ox, oy), (nx, ny), size) for ox, oy, nx, ny in rows)
