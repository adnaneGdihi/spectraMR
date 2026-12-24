"""2-D field kernels on spectramr_io: B0 (D10, D10b), bias (D11), susceptibility (D17), coil
miscalibration (D18), magic angle (D22). Each keeps its registry signature and hands the call to
:func:`call_native`; random fields come from the native counter-based stream."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)

__all__ = [
    "degrade_bias_field",
    "degrade_coil_sensitivity_miscal",
    "degrade_susceptibility",
]


def _given(**options: Any) -> dict[str, Any]:
    """The options that are set; spectramr_io applies its default to an absent one."""
    return {k: v for k, v in options.items() if v is not None}


@native_axis("susceptibility", domain=NativeDomain.COMPLEX)
def degrade_susceptibility(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_dropout_pct: float = 0.5,
    b0_axis: str = "y",
    slice_plane: str = "coronal",
) -> torch.Tensor:
    """D17: dipole field of a random smooth susceptibility map, as phase plus magnitude dropout.

    ``slice_plane="axial"`` is perpendicular to B0 (constant ``-1/3`` kernel); ``sagittal`` and
    ``coronal`` contain B0 along image axis ``b0_axis``. The object is taken as uniform
    through-plane, so axial through-plane effects are not modelled.
    """
    return call_native(
        "susceptibility", x, theta, seed,
        max_dropout_pct=max_dropout_pct, b0_axis=b0_axis, slice_plane=slice_plane,
    )  # fmt: skip


@native_axis("coil_miscal", domain=NativeDomain.COMPLEX)
def degrade_coil_sensitivity_miscal(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_relative_error: float = 1.0,
) -> torch.Tensor:
    """D18: single-coil proxy, the image times a smooth ratio map deviating from 1 with theta."""
    return call_native("coil_miscal", x, theta, seed, max_relative_error=max_relative_error)


@native_axis("bias", domain=NativeDomain.COMPLEX)
def degrade_bias_field(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_log_b: float = 1.2,
) -> torch.Tensor:
    """D11: multiplicative low-frequency log-field, one per subject, shared by its coils."""
    return call_native("bias", x, theta, seed, max_log_b=max_log_b)


@native_axis("b0", domain=NativeDomain.COMPLEX)
def _delegate_b0(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_strength: float = 1.0,
    strength: float | None = None,
) -> torch.Tensor:
    """D10: phase of a random quadratic field map plus intra-voxel dropout."""
    return call_native("b0", x, theta, seed, **_given(max_strength=max_strength, strength=strength))


@native_axis("b0_geometric_distortion", domain=NativeDomain.COMPLEX)
def _delegate_b0_geometric(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_b0_strength: float = 1.0,
    b0_strength: float | None = None,
    dwell_time: float = 5e-5,
    sequence: str = "spin_warp",
) -> torch.Tensor:
    """D10b: voxel shift ``dB0 / BW_px`` along readout (and along PE for ``sequence="epi"``)."""
    return call_native(
        "b0_geometric_distortion", x, theta, seed,
        **_given(max_b0_strength=max_b0_strength, b0_strength=b0_strength,
                 dwell_time=dwell_time, sequence=sequence),
    )  # fmt: skip


@native_axis("magic_angle", domain=NativeDomain.COMPLEX)
def _delegate_magic_angle(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    te: float = 20.0,
    t2_base: float = 10.0,
    t2_magic: float = 30.0,
    collagen_fraction: float = 0.30,
    tissue_class: str = "msk",
    foreground_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """D22: T2 boost in collagen patches on the anatomy support; ``tissue_class="msk"`` only."""
    return call_native(
        "magic_angle", x, theta, seed,
        **_given(te=te, t2_base=t2_base, t2_magic=t2_magic, collagen_fraction=collagen_fraction,
                 tissue_class=tissue_class, foreground_mask=foreground_mask),
    )  # fmt: skip
