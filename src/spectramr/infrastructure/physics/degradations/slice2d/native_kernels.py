"""2-D registry kernels whose one implementation is spectramr_io, on CPU or CUDA.

Each function keeps the signature of the torch kernel it replaced, because the option check and
the sim2rank binder read the accepted keywords off it. The body hands the call to the native seam
on ``x``'s device: a deterministic axis matches the retired torch kernel to float32 round-off, a
stochastic one in distribution (``test_native_kernels.py``). Float64 input, a tensor that requires
grad, and any device but CPU or CUDA are refused by the seam, never cast or moved.
"""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)

__all__ = [
    "degrade_chemical_shift",
    "degrade_nyquist_ghost",
    "degrade_radial_undersampling",
    "degrade_slice_thickness_pve",
    "degrade_stimulated_echo",
    "degrade_t2star_blur",
]


@native_axis("nyquist_ghost", domain=NativeDomain.COMPLEX)
def degrade_nyquist_ghost(
    x: torch.Tensor, theta: float, seed: int = 0, max_phase_rad: float = math.pi
) -> torch.Tensor:
    """D8: N/2 ghost; odd PE lines take the phase ``theta * max_phase_rad``."""
    return call_native("nyquist_ghost", x, theta, seed, max_phase_rad=max_phase_rad)


@native_axis("t2star_blur", domain=NativeDomain.COMPLEX)
def degrade_t2star_blur(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_readout_over_t2: float = 4.0,
    echo: str = "spin",
) -> torch.Tensor:
    """D12: readout relaxation, ``exp(-r|f|)`` (spin) or ``exp(-r f)`` (gradient) along readout.

    ``r = theta * max_readout_over_t2``; at ``r = 0`` the input is returned as given.
    """
    if theta * max_readout_over_t2 <= 0.0 and echo in ("spin", "gradient"):
        return x
    return call_native(
        "t2star_blur", x, theta, seed, max_readout_over_t2=max_readout_over_t2, echo=echo
    )


@native_axis("slice_pve", domain=NativeDomain.COMPLEX)
def degrade_slice_thickness_pve(
    x: torch.Tensor, theta: float, seed: int = 0, max_kernel_px: int = 20
) -> torch.Tensor:
    """D13: in-plane proxy for through-plane PVE, a readout Gaussian of std ``theta*max/4`` px.

    Below a 1e-3 px std the input is returned as given.
    """
    if float(theta) * (max_kernel_px / 4.0) < 1e-3:
        return x
    return call_native("slice_pve", x, theta, seed, max_kernel_px=max_kernel_px)


@native_axis("stimulated_echo", domain=NativeDomain.COMPLEX)
def degrade_stimulated_echo(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_amp: float = 0.40,
    max_shift_px: float = 6.0,
) -> torch.Tensor:
    """D26: stimulated-echo ghost, amplitude ``theta*max_amp`` shifted up to ``max_shift_px``."""
    return call_native("stimulated_echo", x, theta, seed, max_amp=max_amp, max_shift_px=max_shift_px)


@native_axis("radial_undersamp", domain=NativeDomain.COMPLEX)
def degrade_radial_undersampling(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    R_max: float = 8.0,  # noqa: N803
) -> torch.Tensor:
    """D5: golden-angle spokes on the Cartesian grid keeping ``1/R`` of k-space, ``R`` 1 to ``R_max``."""
    return call_native("radial_undersamp", x, theta, seed, R_max=R_max)


@native_axis("chemical_shift", domain=NativeDomain.COMPLEX)
def degrade_chemical_shift(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_shift_pixels: float = 14.0,
    b0_T: float | None = None,  # noqa: N803
    bw_per_pixel_hz: float | None = None,
    shift_pixels: float | None = None,
    sigma_cs_ppm: float | None = None,
    fat_fraction: float | None = None,
    fat_fraction_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """D16: fat-water shift along readout, a theta ramp to ``max_shift_pixels`` px or physical.

    ``b0_T`` with ``bw_per_pixel_hz`` (and ``sigma_cs_ppm``) set the physical shift theta scales;
    ``shift_pixels``, ``fat_fraction`` and the tensor ``fat_fraction_map`` are read too. An option
    left ``None`` is not sent, so spectramr_io applies its own default.
    """
    given = {
        "b0_T": b0_T, "bw_per_pixel_hz": bw_per_pixel_hz, "shift_pixels": shift_pixels,
        "sigma_cs_ppm": sigma_cs_ppm, "fat_fraction": fat_fraction,
        "fat_fraction_map": fat_fraction_map,
    }  # fmt: skip
    given = {k: v for k, v in given.items() if v is not None}
    return call_native("chemical_shift", x, theta, seed, max_shift_pixels=max_shift_pixels, **given)
