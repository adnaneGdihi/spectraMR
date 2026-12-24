"""The volume-only axes, whose one implementation is spectramr_io, on CPU or CUDA.

Each function keeps the signature of the torch kernel it replaced (the option check reads the
accepted keywords off it) and hands ``(x, theta, seed, geometry)`` to the seam's volume path.
Against the retired kernels: through_plane_pve to 1.5e-7 relative, slice_crosstalk bitwise, and
off_resonance_slice_shift and inflow_enhancement bitwise given the field or vessel map; their
seeded draws, and spin_history's, come from the native stream and agree in distribution.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from spectramr.infrastructure.physics.degradations.catalogue.flow import INFLOW_MAX_CM_S
from spectramr.infrastructure.physics.degradations.geometry import AcquisitionGeometry
from spectramr.infrastructure.physics.degradations.native_call import split_kwargs
from spectramr.infrastructure.physics.degrade_seam import (
    UnsupportedDegradationError,
    degrade_volume_axis,
)

__all__ = [
    "inflow_enhancement",
    "off_resonance_slice_shift",
    "slice_crosstalk",
    "spin_history",
    "through_plane_pve",
]


def _native(
    axis: str, x: Tensor, theta: float, seed: int, geometry: AcquisitionGeometry, *, real_out: bool,
    **kwargs: Any,
) -> Tensor:  # fmt: skip
    if x.dtype not in (torch.float32, torch.complex64):
        raise UnsupportedDegradationError(
            f"{axis}: x must be float32 or complex64, got {x.dtype}; spectramr_io runs no other"
        )
    options, inputs = split_kwargs(axis, kwargs)
    # The torch kernels returned a complex volume for a real one, except inflow (real stays real).
    xc = x if real_out or x.is_complex() else x.to(torch.complex64)
    return degrade_volume_axis(
        axis, xc, theta, seed, geometry.to_meta(), options=options or None, inputs=inputs or None
    )


def slice_crosstalk(
    x: Tensor,
    theta: float,
    seed: int,
    geometry: AcquisitionGeometry,
    tr_ms: float = 500.0,
    t1_ms: float = 1000.0,
    max_sigma_per_thickness: float = 0.5,
) -> Tensor:
    """D60: scale each slice by the saturation its adjacent slices left in it."""
    return _native(
        "slice_crosstalk", x, theta, seed, geometry, real_out=False,
        tr_ms=tr_ms, t1_ms=t1_ms, max_sigma_per_thickness=max_sigma_per_thickness,
    )  # fmt: skip


def through_plane_pve(x: Tensor, theta: float, seed: int, geometry: AcquisitionGeometry) -> Tensor:
    """D61: convolve the stack with the slice profile (multislice) or taper kz (3-D)."""
    return _native("through_plane_pve", x, theta, seed, geometry, real_out=False)


def spin_history(
    x: Tensor,
    theta: float,
    seed: int,
    geometry: AcquisitionGeometry,
    fa_deg: float = 30.0,
    tr_ms: float = 50.0,
    t1_ms: float = 1000.0,
    peak_dz_mm: float = 5.0,
) -> Tensor:
    """D62: per-shot through-plane displacement with the magnetisation history it carries."""
    return _native(
        "spin_history", x, theta, seed, geometry, real_out=False,
        fa_deg=fa_deg, tr_ms=tr_ms, t1_ms=t1_ms, peak_dz_mm=peak_dz_mm,
    )  # fmt: skip


def off_resonance_slice_shift(
    x: Tensor,
    theta: float,
    seed: int,
    geometry: AcquisitionGeometry,
    b0_map_hz: Tensor | None = None,
    bw_rf_hz: float = 1000.0,
    peak_hz: float | None = None,
    field_scale: float | None = None,
    gradient_max_mT_per_m: float | None = None,  # noqa: N803
    profile_field_scale: float | None = None,
) -> Tensor:
    """D63: resample along D at ``z + thk * df / BW_rf``, ``df`` theta times the field in Hz."""
    return _native(
        "off_resonance_slice_shift", x, theta, seed, geometry, real_out=False,
        bw_rf_hz=bw_rf_hz, peak_hz=peak_hz, field_scale=field_scale,
        gradient_max_mT_per_m=gradient_max_mT_per_m, profile_field_scale=profile_field_scale,
        **({} if b0_map_hz is None else {"b0_map_hz": b0_map_hz}),
    )  # fmt: skip


def inflow_enhancement(
    x: Tensor,
    theta: float,
    seed: int,
    geometry: AcquisitionGeometry,
    *,
    vessel_map: Tensor | None = None,
    tr_ms: float = 30.0,
    t1_ms: float = 1500.0,
    fa_deg: float = 30.0,
    max_velocity_cm_s: float = INFLOW_MAX_CM_S,
) -> Tensor:
    """D39: vessel signal times the spoiled-GRE inflow gain at ``v = theta * max_velocity_cm_s``."""
    return _native(
        "inflow_enhancement", x, theta, seed, geometry, real_out=True,
        tr_ms=tr_ms, t1_ms=t1_ms, fa_deg=fa_deg, max_velocity_cm_s=max_velocity_cm_s,
        **({} if vessel_map is None else {"vessel_map": vessel_map}),
    )  # fmt: skip
