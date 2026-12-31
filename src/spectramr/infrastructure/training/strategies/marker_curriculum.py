"""Which synthetic markers the privileged teacher still sees as the curriculum decays."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _marker_regions(field: torch.Tensor) -> torch.Tensor:
    """``[B, H*W]`` flat index of the marker centre each pixel climbs to.

    A pixel points to the largest value in its 3x3 neighbourhood; pointer jumping then follows
    the chain to the local maximum, so each marker owns one connected region.
    """
    top, index = F.max_pool2d(field, 3, stride=1, padding=1, return_indices=True)
    flat = field.flatten(1)
    own = torch.arange(flat.shape[1], device=field.device).expand_as(flat)
    parent = torch.where(flat >= top.flatten(1), own, index.flatten(1))
    for _ in range(int(flat.shape[1]).bit_length()):
        parent = parent.gather(1, parent)
    return parent


def marker_keep_mask(
    marker: torch.Tensor, keep_fraction: float, generator: torch.Generator
) -> torch.Tensor:
    """``[B, 1, H, W]`` mask keeping ``round(keep_fraction * N_m)`` whole markers per sample.

    The curriculum of spec 4.3 decays the number of markers in
    ``x_m(r) = sum_j rho_j Phi_j``, so a marker is kept or dropped entirely, at full
    amplitude. The kept ones are drawn from ``generator``, uniformly over the image.
    """
    if marker.ndim != 4:
        raise ValueError(f"expected a [B, C, H, W] marker field; got {tuple(marker.shape)}.")
    if keep_fraction <= 0.0:
        return marker.new_zeros((marker.shape[0], 1, *marker.shape[-2:]))
    field = marker.abs().sum(dim=1, keepdim=True)
    region = _marker_regions(field)
    flat = field.flatten(1)
    own = torch.arange(flat.shape[1], device=field.device)
    # The floor drops the numerically flat tails between markers, which are maxima of nothing.
    centre = (region == own) & (flat > 1e-3 * flat.amax(dim=1, keepdim=True))
    draw = torch.rand(flat.shape, generator=generator).to(field.device, non_blocking=True)
    rank = torch.where(centre, draw, 2.0).argsort(dim=1).argsort(dim=1)
    budget = (float(keep_fraction) * centre.sum(dim=1, keepdim=True)).round()
    kept = centre & (rank < budget)
    return kept.gather(1, region).view_as(field).to(marker.dtype)


__all__ = ["marker_keep_mask"]
