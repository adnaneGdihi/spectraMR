"""Where an acquisition sits in a twin input: the provider's verdict, unpadding and padding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from spectramr.core.acquired_extent import AcquiredRegion

__all__ = ["checked_region", "pad_to", "unpad"]


def checked_region(
    acquired: AcquiredRegion | Sequence[AcquiredRegion] | None, size: tuple[int, int]
) -> AcquiredRegion | None:
    """The one region of a twin call, or a refusal; ``acquired`` holds one region per sample."""
    if acquired is None:
        return None
    regions = (acquired,) if isinstance(acquired, AcquiredRegion) else tuple(acquired)
    if not regions:
        raise ValueError("acquired= holds no region")
    for region in regions:
        if tuple(region.input_size) != size:
            raise ValueError(
                f"the acquired region was computed for a {region.input_size} input, but the "
                f"twin got {size}"
            )
        if not region.is_inside_input:
            raise ValueError(
                f"the twin got a crop or a window of an acquisition: a {size} input holds part "
                f"of a {region.size} acquisition at offset {region.offset}. The twin runs on "
                "whole acquisitions only; set data.sampling.patch_size to at least the slice, "
                "and crop after the twin."
            )
    if any(r != regions[0] for r in regions[1:]):
        raise ValueError(
            "the batch mixes acquisitions at different regions "
            f"({sorted({(r.offset, r.size) for r in regions})}); the twin runs one region per "
            "call, so batch samples of one native size together"
        )
    return regions[0]


def unpad(value: Any, region: AcquiredRegion) -> Any:
    """The acquired region of an input-grid tensor; anything else is passed through."""
    if not torch.is_tensor(value) or value.dim() < 2:
        return value
    if tuple(value.shape[-2:]) != tuple(region.input_size):
        return value
    (oh, ow), (nh, nw) = region.offset, region.size
    return value[..., oh : oh + nh, ow : ow + nw]


def pad_to(value: torch.Tensor, region: AcquiredRegion) -> torch.Tensor:
    """A native-grid tensor placed back at its region of the input grid, zeros elsewhere."""
    (oh, ow), (nh, nw) = region.offset, region.size
    out = value.new_zeros(*value.shape[:-2], *region.input_size)
    out[..., oh : oh + nh, ow : ow + nw] = value
    return out
