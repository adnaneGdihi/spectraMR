"""Smooth cubic displacement of the anatomy in a low-field scan, in scanner coordinates.

``d(u) = sum c_e u^e`` in mm, with ``u`` the RAS position over half the field of view and ``e``
every monomial of total order 0 to 3. The scan at ``x`` shows the anatomy at ``x + d(u(x))``.
"""

from __future__ import annotations

from itertools import product

import torch

from spectramr.core.seeding import generator_from_seed

__all__ = ["EXPONENTS", "cubic_basis", "displacement_mm", "displacement_rms", "random_cubic"]

#: ``(a, b, c)`` of ``x^a y^b z^c``.
EXPONENTS = tuple(e for e in product(range(4), repeat=3) if sum(e) <= 3)
#: Half-width of the cube (in ``u``) that holds a head, where the size is measured.
_HEAD = 0.7


def cubic_basis(u: torch.Tensor) -> torch.Tensor:
    """The 20 monomials at ``u`` ``[..., 3]``."""
    powers = torch.stack([torch.ones_like(u), u, u * u, u * u * u], -1)
    x, y, z = powers.unbind(-2)
    return torch.stack([x[..., a] * y[..., b] * z[..., c] for a, b, c in EXPONENTS], -1)


def displacement_mm(coefficients: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """RAS displacement ``[..., 3]`` in mm of the ``[20, 3]`` coefficients at ``u``."""
    return cubic_basis(u) @ coefficients.to(u)


def _head_cube() -> torch.Tensor:
    line = torch.linspace(-_HEAD, _HEAD, 9, dtype=torch.float64)
    return torch.cartesian_prod(line, line, line)


def displacement_rms(coefficients: torch.Tensor) -> float:
    """Root mean square length in mm over the central cube that holds the head."""
    d = displacement_mm(coefficients.double(), _head_cube())
    return float(d.square().sum(-1).mean().sqrt())


def _without_rigid(coefficients: torch.Tensor, half_fov_mm: torch.Tensor) -> torch.Tensor:
    """Take out the translation and the small rotation: a pose is no distortion."""
    u = _head_cube()
    x = u * half_fov_mm
    eye = torch.eye(3, dtype=u.dtype)
    turns = torch.stack([torch.linalg.cross(e.expand_as(x), x) for e in eye], -1)
    rigid = torch.cat([eye.expand(len(u), 3, 3), turns], -1).reshape(-1, 6)
    d = displacement_mm(coefficients, u).reshape(-1, 1)
    rest = d - rigid @ torch.linalg.lstsq(rigid, d).solution
    return torch.linalg.lstsq(cubic_basis(u), rest.reshape(-1, 3)).solution


def random_cubic(rms_mm: float, half_fov_mm: tuple[float, float, float], seed: int) -> torch.Tensor:
    """Coefficients ``[20, 3]`` of a random distortion of the given size, free of any pose.

    Drawn on the CPU whatever the compute device, so a seed names one distortion.
    """
    if not rms_mm > 0:
        raise ValueError(f"rms_mm must be > 0; got {rms_mm}")
    draw = torch.randn(len(EXPONENTS), 3, generator=generator_from_seed(seed), dtype=torch.float64)
    shape = _without_rigid(draw, torch.tensor(half_fov_mm, dtype=torch.float64))
    return shape * (rms_mm / displacement_rms(shape))
