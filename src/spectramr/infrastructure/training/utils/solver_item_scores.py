"""The scored pair of one output of a solver and its reference, and their metrics.

A voxel counts where the item's ``valid`` region and the reference hold a value. One the method marks
invalid stays in the count of failed voxels, so failing on the hard ones cannot pass for a better fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.index.solver_items_record import Reference
from spectramr.infrastructure.training.utils.support_metrics import (
    POINTWISE_METRICS,
    ValidVoxelViews,
)
from spectramr.models.generators.classical_recon_items import COMBINED
from spectramr.models.generators.classical_recon_volumes import without_region_mean

__all__ = ["output_scores", "scored_pair"]


def _over_components(region: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``region (..., H, W)`` on ``like``, whose components lie just before the plane."""
    while region.ndim < like.ndim:
        region = region.unsqueeze(-3) if region.ndim > 1 else region.unsqueeze(0)
    try:
        return region.expand(like.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"solver_items: a region of {tuple(region.shape)} for an output of {tuple(like.shape)}."
        ) from exc


def scored_pair(
    outputs: Mapping[str, torch.Tensor],
    reference: torch.Tensor,
    stated: Reference,
    region: torch.Tensor | None,
    up_to: str | None,
    signed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(output, reference, factor)``, real and of one shape, NaN where either holds no value.

    A complex pair is compared by real and imaginary part, a complex output against a real reference
    by magnitude, or by its real part when the item's data are ``signed``: a method that computes in
    complex numbers then keeps the sign. ``factor`` is the one that fitted the output, for ``up_to: scale``.
    """
    if stated.output not in outputs:
        raise ValueError(f"solver_items: no output {stated.output!r} came back: {sorted(outputs)}.")
    value = outputs[stated.output]
    valid = outputs.get("valid")
    # The combined image is this route's own: a ``valid`` of another plane speaks for the fit beside it.
    if valid is not None and stated.output == COMBINED and valid.shape[-2:] != value.shape[-2:]:
        valid = None
    valid = None if valid is None else _over_components(valid, value)
    if stated.select is not None:
        axis, index = stated.select
        value = value.select(axis, index)
        valid = None if valid is None else valid.select(axis, index)
    if value.shape != reference.shape:
        raise ValueError(
            f"solver_items: the output {stated.output!r} is {tuple(value.shape)} and its reference "
            f"{tuple(reference.shape)}."
        )
    if reference.is_complex() and not value.is_complex():
        raise ValueError(f"solver_items: {stated.output!r} is real and its reference complex.")
    if value.is_complex() and not reference.is_complex():
        value = value.real if signed else value.abs()
    known = torch.isfinite(reference)
    if region is not None:
        known = known & (_over_components(region, reference) != 0)
    solved = torch.isfinite(value)
    if valid is not None:
        solved = solved & (valid != 0)
    both, factor = known & solved, None
    if up_to == "constant":
        if value.is_complex():
            raise ValueError(
                f"solver_items: up_to constant is for real maps, not {stated.output!r}."
            )
        value = without_region_mean(value[None], both[None])[0]
        reference = without_region_mean(reference[None], both[None])[0]
    elif up_to == "scale":
        x, y = value.where(both, 0).flatten(), reference.where(both, 0).flatten()
        tiny = torch.finfo(torch.float32).tiny
        factor = torch.linalg.vecdot(x, y) / x.abs().square().sum().clamp_min(tiny)
        value, factor = value * factor, factor.abs()
    if value.is_complex():
        value, reference = torch.view_as_real(value), torch.view_as_real(reference)
        known, solved = known[..., None], solved[..., None]
    nan = float("nan")
    return value.masked_fill(~solved, nan), reference.masked_fill(~known, nan), factor


def output_scores(computer: Any, value: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """The configured metrics of a :func:`scored_pair`, and the shares ``ValidVoxelViews`` counts.

    The peak of the reference is the data range. A metric that reads neighbourhoods takes the pair
    plane by plane, and is refused where a voxel holds no value.
    """
    peak = float(reference.abs().nan_to_num(0.0).amax())
    names = set(computer.get_metric_names())
    views = ValidVoxelViews(value[None], reference[None])
    scores = views.compute(computer, only=names & POINTWISE_METRICS, data_range=peak)
    if spatial := names - POINTWISE_METRICS:
        if not bool((torch.isfinite(value) & torch.isfinite(reference)).all()):
            raise ValueError(
                f"solver_items: {sorted(spatial)} read neighbourhoods, and this item leaves voxels "
                f"out; choose from {sorted(POINTWISE_METRICS)}."
            )
        planes = (x.reshape(-1, 1, *x.shape[-2:]) for x in (value, reference))
        scores |= computer.compute(*planes, only=spatial, data_range=peak)
    return scores
