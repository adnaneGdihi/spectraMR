"""The readout axis of a phase-contrast volume, for a network that reconstructs readout slices.

A sampled readout is transformed exactly, so a volume ``[B, C, E, T, X, H, W]`` is ``X`` independent
k-spaces over the two phase-encoded axes. The network takes them as a batch; losses and scores keep the
volume, because a readout position in air alone has no signal to normalise by.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

__all__ = [
    "every_readout",
    "folded",
    "is_volume",
    "readout_stride",
    "readouts",
    "reconstructed",
    "simulated_slab",
    "volume_rows",
]

#: Where the readout axis stands, counted from the end, in every array of a volume.
READOUT = -3


def is_volume(batch: Any) -> bool:
    return batch.input.ndim == 7


def simulated_slab(data: Any) -> Any:
    """``phase_contrast.volume`` of a ``scanner_twin`` data block; None without one."""
    twin = data.scanner_twin if data.dataset_type == "scanner_twin" else None
    flow = twin and twin.phase_contrast
    return flow and flow.volume


def readout_stride(data: Any) -> int:
    """``readout_stride`` of the simulated slab; 1 for any other source."""
    slab = simulated_slab(data)
    return slab.readout_stride if slab else 1


def folded(x: torch.Tensor) -> torch.Tensor:
    """``[B, ..., X, H, W]`` as ``[B * X, ..., H, W]``."""
    return x.movedim(READOUT, 1).flatten(0, 1)


def readouts(batch: Any, reference: torch.Tensor, start: int, stride: int) -> dict[str, Any]:
    """The k-space, mask, coil maps and ``reference`` of every ``stride``-th readout position."""
    every = {"input": batch.input, "mask": batch.mask, "coil_maps": batch.coil_maps}
    at = slice(start % stride, None, stride)
    return {
        name: x if x.shape[READOUT] == 1 else x[..., at, :, :]
        for name, x in {**every, "reference": reference}.items()
    }


def reconstructed(generator: Callable[..., torch.Tensor], part: Mapping[str, Any]) -> torch.Tensor:
    """``[B, E, T, X, H, W]`` images of :func:`readouts`, each position through ``generator``."""
    kspace, mask = part["input"], part["mask"]
    many = kspace.shape[READOUT]
    mask = mask.expand(*mask.shape[:READOUT], many, *mask.shape[READOUT + 1 :])
    images = generator(folded(kspace), folded(mask), folded(part["coil_maps"]))
    return images.unflatten(0, (kspace.shape[0], many)).movedim(1, READOUT)


def every_readout(generator: Callable[..., torch.Tensor], batch: Any, stride: int) -> torch.Tensor:
    """The images of the whole volume, in ``stride`` parts that each hold what a training step does."""
    size = -(-batch.input.shape[READOUT] // stride)
    parts = zip(batch.input.split(size, READOUT), batch.coil_maps.split(size, READOUT), strict=True)
    return torch.cat(
        [
            reconstructed(generator, {"input": k, "mask": batch.mask, "coil_maps": c})
            for k, c in parts
        ],
        dim=READOUT,
    )


def volume_rows(
    batch: Any, fields: dict[str, torch.Tensor | None]
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]:
    """The arguments of ``FlowVolumeAccumulator.add``: every readout position as a slice of its
    subject."""
    rows, many = batch.input.shape[0], batch.input.shape[READOUT]
    index = torch.arange(many).repeat(rows)
    return (
        [name for name in batch.get("subject_id") for _ in range(many)],
        index,
        torch.full_like(index, many),
        batch.get("voxel_size_mm").repeat_interleave(many, 0),
        {name: None if x is None else folded(x) for name, x in fields.items()},
    )
