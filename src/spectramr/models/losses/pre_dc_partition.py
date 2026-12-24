"""Which k-space bins each pre-DC fidelity term weighs: the one owner of that partition.

The diffusion strategy scores its generator's PRE-DC prediction with two terms, keyed in the
loss-weight table as ``pre_dc_kspace`` (the null band: acquired bins the rung did not keep)
and ``pre_dc_acquired`` (the rung's own bins). Over the acquired support ``a`` they read

* null band   ``(1 - m) * a``, or ``a`` itself when the rung leaves no such bin and the
  rung term is off (the fully-sampled ``t = 0`` rung, whose only gradient this is) or
  when the mask is unknown;
* rung        ``m * a``, and stands down when the mask is unknown.

So the two weights are disjoint and their union lies inside ``a`` (verified by the Bend law
set ``contribute/loss_weight_table``).
"""

from __future__ import annotations

import torch

__all__ = ["PRE_DC_COLUMNS", "aligned_mask", "pre_dc_weights"]

#: Table key of each pre-DC term -> the metric column it is published under.
PRE_DC_COLUMNS: dict[str, str] = {
    "pre_dc_kspace": "pre_dc_kspace_l1",
    "pre_dc_acquired": "pre_dc_acquired_l1",
}


def aligned_mask(mask: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor | None:
    """``mask`` clamped to [0, 1] and broadcastable to ``ref``, or None when it cannot be.

    A multi-coil mask that does not broadcast collapses to one plane: a bin is sampled when
    any coil acquired it.
    """
    if mask is None or not torch.is_tensor(mask):
        return None
    m = mask.real if torch.is_complex(mask) else mask
    m = m.to(dtype=ref.dtype, device=ref.device)
    if m.ndim != ref.ndim or m.shape[-2:] != ref.shape[-2:]:
        return None
    if m.shape[1] not in (1, ref.shape[1]):
        m = m.amax(dim=1, keepdim=True)
    return m.clamp(0.0, 1.0)


def pre_dc_weights(
    mask: torch.Tensor | None,
    ref: torch.Tensor,
    support: torch.Tensor | None,
    *,
    null_band_on: bool,
    rung_on: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(null-band weight, rung weight)``, each broadcastable to ``ref`` or None when off.

    Args:
        mask: The rung's sampling mask (``1`` = kept), or None.
        ref: The residual the weights multiply, ``[B, C, H, W]``.
        support: The acquired support ``[B, 1, H, W]``; None means every bin is acquired.
        null_band_on: The table builds ``pre_dc_kspace``.
        rung_on: The table builds ``pre_dc_acquired``.

    A rung weight of None with ``rung_on`` means the mask is unknown and the term stands down.
    """
    a = torch.ones_like(ref[:, :1]) if support is None else support.to(ref.dtype)
    m = aligned_mask(mask, ref)
    rung = None if not rung_on or m is None else m * a
    if not null_band_on:
        return None, rung
    if m is None:
        return a, rung
    null = (1.0 - m) * a
    if rung is None:
        # Load-bearing: a rung with no null band falls back to ``a``; selected without a host read.
        null = torch.where(null.any(), null, a)
    return null, rung
