r"""Voxelwise IR-FISP fingerprints and the (T1, T2) dictionary of the simulated MRF arm.

The sequence is inversion-recovery FISP (Jiang et al., MRM 74(6), 2015) in the extended phase
graph formalism, the same model as
:func:`~spectramr.infrastructure.physics.acquisition.mrf_crlb.ir_fisp_signal_and_jacobian`
(a parity test pins the two). This version drops the parameter tangents and takes one flip
angle per voxel, so a transmit field can be applied. A spoiled steady state would not do: at a
fixed TE its T2 dependence is one factor common to all time points, which the normalised
matching removes.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch.nn.functional import normalize

#: Log ranges (ms) that the two normalised parameters in ``[0, 1]`` span.
T1_LOG = (math.log(100.0), math.log(3000.0))
T2_LOG = (math.log(20.0), math.log(500.0))
TR_MS, TE_MS, FLIP_DEG = 10.0, 2.0, 60.0


def flip_schedule(n: int) -> list[float]:
    """Sinusoidal flip-angle train (rad) as host floats."""
    return (torch.sin(torch.linspace(0.1, math.pi, n)) * math.radians(FLIP_DEG)).tolist()


def _denormalise(f: torch.Tensor, log_range: tuple[float, float]) -> torch.Tensor:
    return torch.exp(log_range[0] + (log_range[1] - log_range[0]) * f)


def physical_t2(f_t1: torch.Tensor, f_t2: torch.Tensor) -> torch.Tensor:
    """``f_t2`` limited to tissues with ``T2 <= T1``."""
    log_t1 = T1_LOG[0] + (T1_LOG[1] - T1_LOG[0]) * f_t1
    limit = (log_t1 - T2_LOG[0]) / (T2_LOG[1] - T2_LOG[0])
    return torch.minimum(f_t2, limit)


def ir_fisp_fingerprint(
    f_t1: torch.Tensor,
    f_t2: torch.Tensor,
    n_timepoints: int,
    b1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unit-M0 fingerprint ``[..., T]`` of the normalised tissue parameters.

    Args:
        f_t1: Normalised log T1, any shape.
        f_t2: Normalised log T2, same shape.
        n_timepoints: Excitations in the train.
        b1: Transmit scale of the flip angle, same shape; ``None`` is a uniform field.
    """
    # Configuration states [..., order]; an order above T / 2 cannot return to the echo.
    n_orders = n_timepoints // 2 + 1
    fp = f_t1.new_zeros((*f_t1.shape, n_orders))
    fm, z = torch.zeros_like(fp), torch.zeros_like(fp)
    z[..., 0] = -1.0  # ideal inversion
    equilibrium = f_t1.new_zeros(n_orders)
    equilibrium[0] = 1.0

    def relaxation(tau: float) -> Callable[..., tuple[torch.Tensor, ...]]:
        e1 = torch.exp(-tau / _denormalise(f_t1, T1_LOG)).unsqueeze(-1)
        e2 = torch.exp(-tau / _denormalise(f_t2, T2_LOG)).unsqueeze(-1)
        regrowth = (1.0 - e1) * equilibrium
        return lambda fp, fm, z: (fp * e2, fm * e2, z * e1 + regrowth)

    to_echo, to_next_pulse = relaxation(TE_MS), relaxation(TR_MS - TE_MS)
    scale = torch.ones_like(f_t1) if b1 is None else b1
    reads = []
    for angle in flip_schedule(n_timepoints):
        alpha = (angle * scale).unsqueeze(-1)
        sin_a, cos_a = alpha.sin(), alpha.cos()
        c2, s2 = 0.5 * (1.0 + cos_a), 0.5 * (1.0 - cos_a)
        fp, fm, z = (
            c2 * fp - s2 * fm + sin_a * z,
            -s2 * fp + c2 * fm + sin_a * z,
            -0.5 * sin_a * (fp + fm) + cos_a * z,
        )
        fp, fm, z = to_echo(fp, fm, z)
        reads.append(fp[..., 0])
        fp, fm, z = to_next_pulse(fp, fm, z)
        # Unbalanced gradient: F+ up one order, F- down, F+_0 refilled from F-_1.
        fm = torch.cat([fm[..., 1:], torch.zeros_like(fm[..., :1])], dim=-1)
        fp = torch.cat([fm[..., :1], fp[..., :-1]], dim=-1)
    return torch.stack(reads, dim=-1)


def mrf_dictionary(
    n_timepoints: int, dict_size: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(atoms [N, T], params [N, 2])`` on a square log grid with ``T2 <= T1``, ``N <= dict_size``."""
    if dict_size < 4:
        raise ValueError(f"dict_size must be >= 4 for a (T1, T2) grid, got {dict_size}")
    best = None
    for side in range(2, dict_size + 1):
        axis = torch.linspace(0.0, 1.0, side, device=device)
        params = torch.cartesian_prod(axis, axis)
        params = params[physical_t2(params[:, 0], params[:, 1]) >= params[:, 1]]
        if params.shape[0] > dict_size:
            break
        best = params
    return ir_fisp_fingerprint(best[:, 0], best[:, 1], n_timepoints), best  # ty: ignore[invalid-explicit-return, not-subscriptable]


def invert_mrf(stack: torch.Tensor, dict_size: int = 500) -> torch.Tensor:
    """Normalised ``(T1, T2)`` ``[B, 2, H, W]`` of a ``[B, T, H, W]`` series by dictionary matching."""
    atoms, params = mrf_dictionary(stack.shape[1], dict_size, stack.device)
    scores = torch.einsum("bthw,nt->bnhw", normalize(stack, dim=1), normalize(atoms, dim=1))
    return params[scores.argmax(dim=1)].permute(0, 3, 1, 2)


__all__ = [
    "flip_schedule",
    "invert_mrf",
    "ir_fisp_fingerprint",
    "mrf_dictionary",
    "physical_t2",
]
