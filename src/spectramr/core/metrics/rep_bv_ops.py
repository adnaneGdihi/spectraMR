"""Helpers the Rep-BV metrics share: coil-image energy, phase alignment, the reference noise trace."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from spectramr.core.metrics.coil_manifold import (
    coil_images,
    null_space_energy,
    require_kspace_domain,
)
from spectramr.core.metrics.context import MetricContext, resolve_context

__all__ = ["align", "energy", "images", "kspace_context", "noise_trace", "sample_mean"]


def energy(z: Tensor) -> Tensor:
    """Coil-summed ``|z|^2`` per pixel, ``[B, H, W]``."""
    return (z.real.square() + z.imag.square()).sum(1)


def align(moving: Tensor, fixed: Tensor) -> Tensor:
    """``moving`` rotated by the per-sample global phase that best matches ``fixed``."""
    inner = (moving.conj() * fixed).sum(dim=(1, 2, 3), keepdim=True)
    magnitude = inner.abs()
    rotation = inner / magnitude.clamp(min=torch.finfo(magnitude.dtype).tiny)
    return moving * torch.where(magnitude > 0, rotation, torch.ones_like(rotation))


def images(tensor: Tensor | None, *, field: str, metric: str) -> Tensor:
    if tensor is None:
        raise ValueError(f"{metric} needs MetricContext.{field} and it was not supplied.")
    return coil_images(tensor, name=field)


def noise_trace(images: Tensor, maps: Tensor, *, metric: str) -> Tensor:
    """Per-pixel ``tr Sigma`` of each sample's noise, ``[B]``, from its coil null space.

    Weighted within a slice only: a weight total over the batch would make every slice's value
    depend on the slices it was batched with. ``nan`` for a slice whose maps are all zero.
    """
    coils = images.shape[1]
    if coils < 2:
        raise ValueError(f"{metric}: a single coil has no null space to read noise from.")
    residual, weights = null_space_energy(images, maps)
    total = weights.sum(dim=(1, 2))
    mean = (weights * residual).sum(dim=(1, 2)) / total.clamp(min=torch.finfo(total.dtype).tiny)
    return coils / (coils - 1) * torch.where(total > 0, mean, torch.full_like(mean, float("nan")))


def sample_mean(values: Tensor) -> Tensor:
    """Batch value of a ``[B, ...]`` per-slice metric: the mean over the slices it is defined on.

    A slice with no map support is undefined (``nan``) and left out, as a batch-wide weight left
    it out before; ``nan`` when no slice is defined, which the computer reports not applicable.
    """
    defined = ~torch.isnan(values)
    count = defined.sum(dim=0)
    mean = torch.where(defined, values, torch.zeros_like(values)).sum(dim=0) / count.clamp(min=1)
    return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))


def kspace_context(
    metric: str, context: MetricContext | None, kwargs: dict[str, Any]
) -> MetricContext:
    ctx = resolve_context(context, kwargs)
    require_kspace_domain(ctx.signal_domain, metric=metric)
    return ctx
