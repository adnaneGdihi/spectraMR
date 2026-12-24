"""Registry of Stage A residual scale providers (``SPEC_PHASE6_STAGE_A.md`` §3).

A provider maps the posterior mean, the cell map of
:func:`~spectramr.models.diffusion.null_space_residual.ring_gap_cells`, the contrast names, the
acceleration and the measured noise std to the ``[B, H, W]`` object k-space std of the draw.
``calibrated_gaussian`` reads a plain kappa mapping keyed by :func:`kappa_key`; contrasts are
keyed by name, never by the ``CONTRAST_MAP`` integer.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from spectramr.models.diffusion.null_space_residual import (
    N_RINGS,
    cell_label,
    open_cells,
    validate_gap_edges,
)

__all__ = [
    "RESIDUAL_SCALES",
    "CalibratedGaussianScale",
    "ResidualScale",
    "kappa_key",
    "register_residual_scale",
    "resolve_residual_scale",
]


@runtime_checkable
class ResidualScale(Protocol):
    """Per-bin object k-space std of the Stage A residual."""

    def scale(
        self, mu: Tensor, cells: Tensor, contrast: list[str], accel: float, noise_sigma: Tensor
    ) -> Tensor: ...


#: Provider name -> class; filled by :func:`register_residual_scale`.
RESIDUAL_SCALES: dict[str, type] = {}


def register_residual_scale(name: str) -> Callable[[type], type]:
    """Register a provider class under ``name``; a second registration of a name raises."""

    def decorator(cls: type) -> type:
        if name in RESIDUAL_SCALES:
            raise ValueError(f"residual scale {name!r} is already registered.")
        RESIDUAL_SCALES[name] = cls
        return cls

    return decorator


def resolve_residual_scale(name: str, **deps: object) -> ResidualScale:
    """Instantiate the provider registered as ``name`` with ``deps``; an unknown name raises."""
    if name not in RESIDUAL_SCALES:
        raise ValueError(f"Unknown residual scale {name!r}. Registered: {sorted(RESIDUAL_SCALES)}.")
    return RESIDUAL_SCALES[name](**deps)


def _accel_label(accel: float) -> str:
    if isinstance(accel, bool) or not isinstance(accel, (int, float)):
        raise ValueError(f"accel must be a number, got {accel!r}.")
    if not math.isfinite(accel) or accel <= 0:
        raise ValueError(f"accel must be finite and > 0, got {accel!r}.")
    return f"R{float(accel):g}"


def kappa_key(cell: str, contrast: str, accel: float) -> str:
    """The one spelling of a calibration key: ``"<ring>/gap<b>/<contrast>/R<accel>"``."""
    if not isinstance(contrast, str) or not contrast:
        raise ValueError(f"contrast must be a non-empty name, got {contrast!r}.")
    return f"{cell}/{contrast}/{_accel_label(accel)}"


@register_residual_scale("calibrated_gaussian")
class CalibratedGaussianScale:
    """``s = sigma_s sqrt(kappa[cell, contrast, R])``; zero in every closed cell.

    Every open cell of a requested contrast and acceleration must carry a key: a cell the
    calibration closed is stored as an explicit ``0.0``, so an absent key raises.
    """

    def __init__(self, kappa: Mapping[str, float], gap_edges: Sequence[int]) -> None:
        self.gap_edges = validate_gap_edges(gap_edges)
        for key, value in kappa.items():
            if not isinstance(key, str):
                raise ValueError(f"kappa keys must be strings, got {key!r}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"kappa[{key!r}] must be a number, got {value!r}.")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"kappa[{key!r}] must be finite and >= 0, got {value!r}.")
        self.kappa = {k: float(v) for k, v in kappa.items()}

    def _table(self, names: list[str], accel: float) -> Tensor:
        """``[len(names), N_RINGS * len(gap_edges)]`` kappa; rule-closed cells stay 0."""
        table = torch.zeros(len(names), N_RINGS * len(self.gap_edges), dtype=torch.float64)
        for row, name in enumerate(names):
            for cell in open_cells(self.gap_edges):
                key = kappa_key(cell_label(cell, self.gap_edges), name, accel)
                if key not in self.kappa:
                    raise ValueError(
                        f"no calibrated kappa for {key!r}; the artifact covers "
                        f"{len(self.kappa)} keys (closed cells are stored as 0.0)."
                    )
                table[row, cell] = self.kappa[key]
        return table

    def scale(
        self, mu: Tensor, cells: Tensor, contrast: list[str], accel: float, noise_sigma: Tensor
    ) -> Tensor:
        del mu  # a calibrated constant per cell does not depend on the mean
        batch = cells.shape[0]
        if len(contrast) != batch or not all(isinstance(c, str) for c in contrast):
            raise ValueError(f"contrast must be {batch} names, got {contrast!r}.")
        names = sorted(set(contrast))
        row = torch.tensor([names.index(c) for c in contrast], device=cells.device)
        sigma = torch.as_tensor(noise_sigma, device=cells.device).reshape(-1)
        kap = self._table(names, accel).to(device=cells.device, dtype=sigma.dtype)[row]
        flat = cells.reshape(batch, -1)
        per_bin = kap.gather(1, flat.clamp_min(0)).masked_fill(flat < 0, 0.0)
        return sigma.expand(batch)[:, None, None] * per_bin.view(cells.shape).sqrt()
