"""The classical voxelwise estimates a mapping network is scored against."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
    fit_spin_echo_maps,
    spin_echo_fit_defined,
)

from .multi_param_terms import protocols_of

__all__ = ["classical_fit", "fit_batch"]


def fit_batch(
    images: torch.Tensor, table: Any, present: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """:func:`classical_fit` of a batch by its own ``table``; item by item where the items were
    scanned with different timing (``protocols.*.draw``). Validation only."""
    keys = ("TR_ms", "TE_ms", "b_s_per_mm2")
    columns = [torch.as_tensor(row[key]).reshape(-1) for row in table for key in keys]
    if not torch.stack([(value != value[0]).any() for value in columns]).any():
        return classical_fit(images, protocols_of(table), table, present)
    fits = []
    for b in range(images.shape[0]):  # the signal dictionary differs from item to item
        one = [{k: v[b : b + 1] for k, v in row.items()} for row in table]
        held = None if present is None else present[b : b + 1]
        fits.append(classical_fit(images[b : b + 1], protocols_of(one), one, held))
    return {name: torch.cat([fit[name] for fit in fits]) for name in fits[0]}


def classical_fit(
    images: torch.Tensor, protocols: list, table: Any, present: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """:func:`fit_spin_echo_maps` of the contrasts the signal equation holds for, and, for a session
    with an arterial spin labelling pair, ``perfusion`` as control minus label.

    ``table`` rows carry ``asl`` and ``minutes`` for those contrasts: a label image and one taken
    after contrast agent follow other maps than the targets.
    """
    side = [row.get("asl", [None])[0] for row in table]
    keep = [i for i, row in enumerate(table) if side[i] != "label" and "minutes" not in row]
    if not spin_echo_fit_defined([protocols[i] for i in keep]):
        return {}
    if len(keep) == len(table):
        return fit_spin_echo_maps(images, protocols, present=present)
    held = None if present is None else present[:, keep]
    out = fit_spin_echo_maps(images[:, keep], [protocols[i] for i in keep], present=held)
    if "label" in side:
        difference = images[:, side.index("control")] - images[:, side.index("label")]
        out["perfusion"] = difference[:, None].clamp_min(0.0)
    return out
