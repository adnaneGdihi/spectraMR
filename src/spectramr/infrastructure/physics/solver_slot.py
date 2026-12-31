"""One data-consistency step of an unrolled network by a solver layer, in the network's layout.

A model that takes the step states ``solver_data_consistency_slot = True`` and accepts the
constructor argument ``data_consistency``. It holds one layer for all its stages, as MoDL shares its
weight.
"""

from __future__ import annotations

import torch
from torch import nn

from spectramr.data.volume_types import complex_to_channel_stacked
from spectramr.infrastructure.physics.dc_mask import align_dc_mask

__all__ = ["slot_inputs", "slot_step"]

Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def slot_inputs(
    kspace: torch.Tensor | None, mask: torch.Tensor | None, maps: torch.Tensor | None
) -> Inputs:
    """The measurement every stage shares: complex ``[B, C, H, W]`` k-space, its mask, the maps.

    ``kspace`` and ``maps`` may be real with interleaved real and imaginary channels, or carry them
    as a last dim of 2. One coil needs no maps.
    """
    if kspace is None or mask is None:
        missing = "k-space" if kspace is None else "mask"
        raise ValueError(
            f"the data-consistency solver needs the measured k-space and its mask; no {missing} reached it."
        )
    kspace = _complex(kspace)
    if maps is None:
        if kspace.shape[1] != 1:
            raise ValueError(f"{kspace.shape[1]}-coil data consistency needs the coil maps.")
        maps = kspace.new_ones(1, 1, *kspace.shape[-2:])
    return kspace, align_dc_mask(mask, 1) if mask.dim() == 4 else mask, _complex(maps)


def slot_step(layer: nn.Module, image: torch.Tensor, inputs: Inputs) -> torch.Tensor:
    """``argmin |A x - y|^2 + mu |x - image|^2`` for a ``[B, 1, H, W]`` complex or ``[B, 2, H, W]``
    real image; returns that layout, in single precision."""
    kspace, mask, maps = inputs
    if image.dim() != 4 or image.shape[1] != (1 if image.is_complex() else 2):
        raise ValueError(
            "the data-consistency solver works on one complex image, [B, 1, H, W] or its real and "
            f"imaginary channels [B, 2, H, W]; got {image.dtype} {tuple(image.shape)}."
        )
    out = layer(kspace, _complex(image)[:, 0], mask=mask, maps=maps)
    if image.is_complex():
        return out[:, None]
    return complex_to_channel_stacked(out[:, None])


def _complex(t: torch.Tensor) -> torch.Tensor:
    """``t`` as complex ``[B, C, H, W]``; half precision is lifted to single."""
    if not t.is_complex():
        t = t.float()
        if t.shape[-1] != 2:
            if t.shape[1] % 2:
                raise ValueError(f"{tuple(t.shape)} has no pairs of real and imaginary channels.")
            # ``channel_stacked_to_complex`` rounds the gradient of the network before it otherwise.
            t = t.unflatten(1, (-1, 2)).movedim(2, -1)
        t = torch.view_as_complex(t.contiguous())
    t = t.to(torch.complex64) if t.dtype == torch.complex32 else t
    return t[:, None] if t.dim() == 3 else t
