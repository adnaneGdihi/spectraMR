"""Slice-profile stamp and the replicated-stack anchor of ``SliceToVolumeStrategy``.

Split out of ``slice_to_volume_strategy``: the loader's slice-profile stamp read off a
batch and the through-plane anchor used when the stack was built by replication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.data.subject_keys import (
    SLICE_PROFILE_RATIO_KEY,
    SLICE_PROFILE_Z_AXIS_KEY,
)
from spectramr.models.losses.elementary import shared_loss

__all__ = ["SliceProfileStamp", "read_slice_profile_stamp", "replicated_stack_anchor"]


@dataclass(frozen=True)
class SliceProfileStamp:
    """Decimation applied by ``slice_profile``, plus the patch z-start when cropped."""

    ratio: int
    batch_dim: int
    z_start: torch.Tensor | None  # (B,) patch start along the through-plane axis


def _uniform(values: Any, key: str) -> int:
    vals = {int(v) for v in values} if isinstance(values, (list, tuple)) else {int(values)}
    if len(vals) != 1:
        raise ValueError(f"slice_to_volume: batch mixes {key} values {sorted(vals)}")
    return vals.pop()


def read_slice_profile_stamp(batch: Any) -> SliceProfileStamp | None:
    """Read the transform's stamp from the collated batch (dict or TrainingBatch)."""
    ratio = read_batch_field(batch, SLICE_PROFILE_RATIO_KEY)
    if ratio is None:
        return None
    ratio = _uniform(ratio, SLICE_PROFILE_RATIO_KEY)
    z_axis = _uniform(read_batch_field(batch, SLICE_PROFILE_Z_AXIS_KEY), SLICE_PROFILE_Z_AXIS_KEY)
    loc = read_batch_field(batch, "location")  # torchio.LOCATION, set by every patch sampler
    # LOCATION is (i0, j0, k0, i1, j1, k1); absent means an uncropped volume (phase 0).
    z_start = loc[:, z_axis - 1] if isinstance(loc, torch.Tensor) else None
    return SliceProfileStamp(ratio=ratio, batch_dim=z_axis + 1, z_start=z_start)


def replicated_stack_anchor(
    x_hi: torch.Tensor, x_lo: torch.Tensor, stamp: SliceProfileStamp
) -> torch.Tensor:
    """Avg-pool ``x_hi`` over each thick-slice block and compare to that block's value.

    The transform decimated the whole volume from index 0 and replicated each thick
    slice ``ratio`` times, so a patch starting at ``k0`` has its first full block at
    ``(-k0) mod ratio``. Only blocks wholly inside the patch enter the term.
    """
    r = stamp.ratio
    if r < 2:
        raise ValueError(
            f"slice_to_volume: slice_profile decimation ratio is {r}; with no "
            "decimation the anchor is an identity MSE. Raise slice_thickness_mm "
            "above the through-plane spacing."
        )
    if x_hi.shape != x_lo.shape:
        raise ValueError(
            f"slice_to_volume: a replicated stack needs D_hi == D_lo; got "
            f"{tuple(x_hi.shape)} vs {tuple(x_lo.shape)}"
        )
    hi = x_hi.movedim(stamp.batch_dim, -1)
    lo = x_lo.movedim(stamp.batch_dim, -1)
    depth, batch = hi.shape[-1], hi.shape[0]
    if stamp.z_start is None:
        phase = torch.zeros(batch, dtype=torch.long, device=hi.device)
        n_blocks = depth // r
    else:
        phase = (-stamp.z_start.to(device=hi.device, dtype=torch.long)) % r
        n_blocks = (depth - r + 1) // r  # fits every phase without a host sync
    if n_blocks < 1:
        raise ValueError(f"slice_to_volume: depth {depth} holds no full block of {r}")
    starts = phase[:, None] + r * torch.arange(n_blocks, device=hi.device)  # (B, n)
    win = (starts[:, :, None] + torch.arange(r, device=hi.device)).reshape(batch, -1)
    lead = hi.shape[1:-1]
    view = (batch,) + (1,) * len(lead)

    def take(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return t.gather(-1, idx.view(*view, -1).expand(*t.shape[:-1], idx.shape[-1]))

    pooled = take(hi, win).unflatten(-1, (n_blocks, r)).mean(-1)
    return shared_loss("l2")(pooled, take(lo, starts))
