"""NUFFT Operations — Golden-Angle Radial Trajectory & Differentiable Forward Model.

The owner of the NUFFT (``nufft2``/``nufft2_adjoint``/``nufft2_dcf``) and its back ends, plus
the module-level forward model, for non-Cartesian MRI simulation and reconstruction.  All operations are fully differentiable,
enabling end-to-end optimisation of implicit representations (MR-NeRF)
directly against raw k-space data.

Trajectory Generation:
    Golden-angle radial sampling uses the angle increment
    :math:`\\Delta\\theta = 111.246°` (golden angle) to provide nearly
    uniform k-space coverage with any number of spokes.

Reference:
    Winkelmann et al., "An Optimal Radial Profile Order Based on the
    Golden Ratio," *IEEE TMI*, 2007.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import ClassVar

import torch
import torch.nn as nn
from torch import Tensor

from spectramr.infrastructure.physics.nufft import (
    _autograd,
    _checks,
    _cuda_backend,
    _native_backend,
)
from spectramr.infrastructure.physics.nufft._types import NufftBackend

logger = logging.getLogger(__name__)

# Radial-MRI golden angle in radians: π·(√5 − 1)/2 ≈ 1.9416 rad ≈ 111.246°
# (Winkelmann et al. 2007). NOTE: this is the radial golden angle, NOT the 2-D
# phyllotaxis angle π·(3 − √5) ≈ 137.508° — the constant previously held the
# latter while every docstring claimed 111.246° (see kspace_trajectory_generator).
GOLDEN_ANGLE = math.pi * (math.sqrt(5.0) - 1.0) / 2.0


class GoldenAngleTrajectory(nn.Module):
    """Generate golden-angle radial k-space trajectories.

    Each spoke is rotated by the golden angle from the previous, ensuring
    near-uniform coverage regardless of the total number of spokes.

    Args:
        im_size: Image dimensions ``(H, W)``.
        num_spokes: Number of radial spokes per frame.
        samples_per_spoke: Readout samples per spoke.
    """

    def __init__(
        self,
        im_size: tuple[int, int] = (256, 256),
        num_spokes: int = 128,
        samples_per_spoke: int = 256,
    ) -> None:
        super().__init__()
        self.im_size = im_size
        self.num_spokes = num_spokes
        self.samples_per_spoke = samples_per_spoke

    def generate(
        self,
        num_frames: int = 1,
        spoke_offset: int = 0,
    ) -> Tensor:
        """Generate k-space trajectory coordinates.

        Args:
            num_frames: Number of temporal frames.
            spoke_offset: Starting spoke index (for multi-frame sequences).

        Returns:
            Trajectory ``[num_frames, 2, num_spokes * samples_per_spoke]``
            with coordinates in ``[-π, π]`` (torchkbnufft convention).
        """
        all_trajectories = []

        for frame in range(num_frames):
            ktraj_list = []
            for spoke_idx in range(self.num_spokes):
                global_spoke = spoke_offset + frame * self.num_spokes + spoke_idx
                angle = global_spoke * GOLDEN_ANGLE

                # Radial samples from -π to π
                r = torch.linspace(-math.pi, math.pi, self.samples_per_spoke)
                kx = r * math.cos(angle)
                ky = r * math.sin(angle)
                ktraj_list.append(torch.stack([kx, ky], dim=0))

            # [2, num_spokes * samples_per_spoke]
            ktraj = torch.cat(ktraj_list, dim=1)
            all_trajectories.append(ktraj)

        return torch.stack(all_trajectories, dim=0)  # [T, 2, N]

    def forward(
        self,
        num_frames: int = 1,
        spoke_offset: int = 0,
    ) -> Tensor:
        """Alias for :meth:`generate`."""
        return self.generate(num_frames, spoke_offset)


class NUFFTForwardModel(nn.Module):
    """Differentiable Non-Uniform FFT forward/adjoint model.

    Forward projection (image → k-space) and adjoint (k-space → image) on non-Cartesian
    trajectories, through the shared NUFFT dispatch with a ``data.nufft_backend`` name.

    Args:
        im_size: Image dimensions ``(H, W)``.
        grid_size_factor: Oversampling factor; every backend uses 2.0, so another value raises.
        numpoints: Interpolation kernel width; every backend uses 6, so another value raises.
        nufft_backend: ``native`` or ``cuda``.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(
        self,
        im_size: tuple[int, int] = (256, 256),
        grid_size_factor: float = 2.0,
        numpoints: int = 6,
        nufft_backend: str = "native",
    ) -> None:
        super().__init__()
        from spectramr.infrastructure.physics.nufft import dispatch  # it imports this module

        if grid_size_factor != 2.0 or numpoints != 6:
            raise ValueError(
                "NUFFTForwardModel runs the dispatch's 2x grid and 6-point kernel; got "
                f"grid_size_factor={grid_size_factor}, numpoints={numpoints}."
            )
        dispatch.check(nufft_backend)
        self.im_size = im_size
        self.nufft_backend = nufft_backend
        self._register_load_state_dict_pre_hook(
            dispatch.drop_retired_tables("nufft_forward", "nufft_adjoint")
        )

    def forward_project(
        self,
        image: Tensor,
        trajectory: Tensor,
    ) -> Tensor:
        """Project image to non-Cartesian k-space.

        Args:
            image: Complex image ``[B, C, H, W]`` (``torch.complex64``).
            trajectory: K-space coordinates ``[B, 2, N]`` or ``[2, N]``.

        Returns:
            K-space data ``[B, C, N]`` (complex).
        """
        from spectramr.infrastructure.physics.nufft import dispatch

        return dispatch.forward(self.nufft_backend, image, trajectory)

    def adjoint_project(
        self,
        kdata: Tensor,
        trajectory: Tensor,
    ) -> Tensor:
        """Adjoint NUFFT: k-space → image.

        Args:
            kdata: K-space data ``[B, C, N]`` (complex).
            trajectory: K-space coordinates ``[B, 2, N]`` or ``[2, N]``.

        Returns:
            Image ``[B, C, H, W]`` (complex).
        """
        from spectramr.infrastructure.physics.nufft import dispatch

        return dispatch.adjoint(self.nufft_backend, kdata, trajectory, self.im_size)

    def forward(
        self,
        image: Tensor,
        trajectory: Tensor,
    ) -> Tensor:
        """Forward pass — alias for :meth:`forward_project`."""
        return self.forward_project(image, trajectory)


# The one NUFFT dispatch: each back end serves one device type, and a tensor is never moved (9b).
_BACKENDS: dict[str, NufftBackend] = {b.NAME: b for b in (_native_backend, _cuda_backend)}


def _backend(backend: str, data: Tensor | None, *fixed: Tensor | None) -> NufftBackend:
    """The back end, after the device checks; ``fixed`` (trajectory, weights) take no gradient."""
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {sorted(_BACKENDS)}, got {backend!r}")
    be = _BACKENDS[backend]
    given = [t for t in (data, *fixed) if t is not None]
    for t in given:
        if t.device != given[0].device:
            raise ValueError(f"NUFFT tensors must share one device, got {t.device} and {given[0].device}")
        if t.device.type != be.DEVICE:
            raise NotImplementedError(
                f"the NUFFT backend {backend!r} has no {t.device.type} back end; got a "
                f"{t.device.type} tensor (it is never moved; {be.DEVICE} tensors only)"
            )
    if any(t is not None and t.requires_grad for t in fixed):
        raise NotImplementedError(
            "the NUFFT takes no gradient with respect to traj or weights; "
            "trajectory gradients belong to nufft_omega_grad"
        )
    return be


def nufft2(image: Tensor, traj: Tensor, *, norm: str, backend: str = _native_backend.NAME) -> Tensor:
    """Image ``(..., H, W)`` to samples ``(..., M)`` at ``traj`` (float32 radians per voxel).

    ``y_j = sum_n x_n exp(-i k_j . (n - N/2))``; row 0 of ``traj`` is on image axis 0. ``norm`` is
    ``"none"`` or ``"ortho"`` (``1/sqrt(H*W)``).
    """
    norm = _checks.check_norm(norm)
    x = _checks.check_complex64("image", image, 2)
    k = _checks.check_traj(traj)
    _checks.check_batch(k, x, "an image", 3)
    be = _backend(backend, image, traj)
    scale = 1.0 / math.sqrt(x.shape[-2] * x.shape[-1]) if norm == "ortho" else 1.0
    return _autograd.Nufft2.apply(x, k, be, scale)


def nufft2_adjoint(
    samples: Tensor,
    traj: Tensor,
    im_size: Sequence[int],
    *,
    norm: str,
    weights: Tensor | None = None,
    backend: str = _native_backend.NAME,
) -> Tensor:
    """Exact adjoint of :func:`nufft2`: samples ``(..., M)`` to an image ``(..., H, W)``.

    ``weights`` ``(M,)`` float32 (a density compensation) multiplies the samples first.
    """
    norm = _checks.check_norm(norm)
    h, w = _checks.check_im_size(im_size)
    y = _checks.check_complex64("samples", samples, 1)
    k = _checks.check_traj(traj)
    if y.shape[-1] != k.shape[-1]:
        raise ValueError(f"samples have {y.shape[-1]} samples, traj has {k.shape[-1]}")
    _checks.check_batch(k, y, "samples", 2)
    wt = _checks.check_weights(weights, k.shape[-1])
    be = _backend(backend, samples, traj, weights)
    scale = 1.0 / math.sqrt(h * w) if norm == "ortho" else 1.0
    return _autograd.Nufft2Adjoint.apply(y, k, wt, (h, w), be, scale)


def nufft2_dcf(
    traj: Tensor, im_size: Sequence[int], *, iterations: int = 10, backend: str = _native_backend.NAME
) -> Tensor:
    """Pipe-Menon density compensation of one ``(2, M)`` trajectory, ``(M,)`` float32."""
    hw = _checks.check_im_size(im_size)
    k = _checks.check_traj(traj)
    if k.dim() != 2:
        raise ValueError(f"nufft2_dcf takes one (2, M) trajectory, got shape {tuple(traj.shape)}")
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError(f"iterations must be a positive int, got {iterations!r}")
    return _backend(backend, None, traj).dcf(k, hw, iterations)


__all__ = [
    "GOLDEN_ANGLE",
    "GoldenAngleTrajectory",
    "NUFFTForwardModel",
    "NufftBackend",
    "nufft2",
    "nufft2_adjoint",
    "nufft2_dcf",
]
