"""Register two repeat sessions of one head and read off the commutator observation.

The hardware-warp identification (:mod:`.hardware_warp_calibration`) consumes, per session pair,
the rigid generator ``xi = (omega, t)`` of the head motion and the non-rigid residual
``phi - h`` of the registration between the two observed images, sampled on points inside the
brain. This module produces both from two same-contrast volumes of the same scanner with
``spectramr_io.spatial``: a rigid fit gives ``h``; symmetric-forces Demons gives a displacement
``d`` with ``moving(h(x + d(x))) ~ fixed(x)``, so the map the theory calls ``phi`` is
``x -> h(x + d(x)) = h(x) + M d(x)`` and the residual is ``M d`` with ``M`` the rotation matrix
of ``h``.

Frame. The observation is in RAS millimetres about the field of view's centre
(:mod:`.scanner_frame`): ``spatial.Grid`` measures in LPS, and a Swoop export puts the NIfTI origin
at the FOV corner, so a ball about the header origin would model the warp where the head is not.
Both sessions must agree on the centre or the pair is refused. Intensities: the scanner
recalibrates gain per session and both the mean-squares metric and Demons assume matched
intensities, so ``moving`` is histogram-matched to ``fixed`` first. Sign: ``phi`` maps
fixed-session to moving-session positions, and the fit is invariant to swapping the sessions, so
the calibrated ``v`` keeps the theory's observed-to-true convention
(:mod:`spectramr.data.hardware_warp_artifacts`).

SimpleITK is not used: its ``SymmetricForcesDemonsRegistrationFilter`` gives a wrong displacement
when the voxel axes are flipped against LPS, as in the 64 mT exports.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from spectramr_io import spatial

from spectramr.core.metrics.tissue_segmentation import _otsu_thresholds
from spectramr.core.quantile import robust_quantile
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.physics.scanner_frame import (
    matrix_to_ras,
    require_shared_frame,
    vectors_to_ras,
)

__all__ = [
    "PairRegistration",
    "foreground_mask",
    "generator_from_rigid",
    "register_session_pair",
    "sample_residual",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PairRegistration:
    """One session pair's observation in RAS mm about ``center``: generator and residual."""

    omega: torch.Tensor  # axis-angle (rad), fixed -> moving
    translation: torch.Tensor  # mm, about ``center``
    rigid_matrix: torch.Tensor  # 3x3 rotation of h
    points: torch.Tensor  # [n, 3] mm relative to ``center``
    residual: torch.Tensor  # [n, 3] mm, phi(x) - h(x) = M d(x)
    center: torch.Tensor  # [3] mm RAS, the FOV centre both sessions share
    n_foreground: int  # voxels inside the fixed image's foreground mask
    n_in_ball: int  # of those, inside the ball, before the cap


def _axis_angle(matrix: np.ndarray) -> np.ndarray:
    """Rotation vector of a proper rotation matrix (the matrix logarithm on SO(3))."""
    cos = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos))
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.zeros(3)
    return axis / norm * angle


def generator_from_rigid(
    transform: np.ndarray, center: np.ndarray | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(omega, t, M)`` of the ``4x4`` rigid ``transform`` rewritten about ``center`` (default
    origin): in ``y = x - center`` it reads ``y -> M y + t``."""
    transform = np.asarray(transform, dtype=np.float64)
    matrix, translation = transform[:3, :3], transform[:3, 3]
    if center is not None:
        translation = translation + (matrix - np.eye(3)) @ np.asarray(center, dtype=np.float64)
    as_t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float64)  # noqa: E731
    return as_t(_axis_angle(matrix)), as_t(translation), as_t(matrix)


def foreground_mask(image: torch.Tensor) -> torch.Tensor:
    """Otsu foreground of ``image`` as a boolean volume."""
    threshold = _otsu_thresholds(image, 2)
    if threshold is None:
        raise ValueError("the fixed image is constant, so it has no foreground")
    return image > threshold[0]


def sample_residual(
    displacement: torch.Tensor,
    grid: spatial.Grid,
    rigid_matrix: torch.Tensor,
    *,
    mask: torch.Tensor,
    ball_radius_mm: float,
    center: np.ndarray | None = None,
    max_points: int = 20000,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(points, residual, n_in_ball)`` on foreground voxels inside the ball about ``center``.

    ``displacement`` is ``(3, X, Y, Z)`` in LPS mm on ``grid``. Points are relative to ``center``,
    the residual is ``M d`` in mm, and at most ``max_points`` voxels are kept, drawn without
    replacement with ``seed`` so a pair's weight is bounded.
    """
    index = np.stack(np.meshgrid(*map(np.arange, grid.size), indexing="ij"), -1).reshape(-1, 3)
    points = torch.as_tensor(grid.points(index), dtype=torch.float64)
    if center is not None:
        points = points - torch.as_tensor(np.asarray(center, dtype=np.float64))
    field = displacement.detach().cpu().double().reshape(3, -1).T
    keep = mask.detach().cpu().reshape(-1) & (points.norm(dim=1) < ball_radius_mm)
    keep &= torch.isfinite(field).all(dim=1)
    index = torch.nonzero(keep).squeeze(1)
    n_in_ball = int(index.numel())
    if n_in_ball == 0:
        raise ValueError(
            "no foreground voxel lies inside the ball; check the mask, center and ball_radius_mm"
        )
    if n_in_ball > max_points:
        gen = generator_from_seed(seed)
        index = index[torch.randperm(n_in_ball, generator=gen)[:max_points]].sort().values
    residual = field[index] @ rigid_matrix.T
    return points[index], residual, n_in_ball


def register_session_pair(
    fixed: torch.Tensor,
    fixed_grid: spatial.Grid,
    moving: torch.Tensor,
    moving_grid: spatial.Grid,
    *,
    ball_radius_mm: float,
    demons_iterations: tuple[int, ...] = (100, 100, 50),
    demons_sigma: float = 2.0,
    max_points: int = 20000,
    seed: int = 0,
    metric: str = "mean_squares",
    histogram_match: bool = True,
    frame_tolerance_mm: float = 1.0,
) -> PairRegistration:
    """The full observation of one pair in RAS about the shared FOV centre.

    ``fixed`` and ``moving`` are real ``(X, Y, Z)`` volumes on one device, which runs the
    registration. ``metric`` is ``mean_squares`` for intensity-matched pairs of one contrast, or
    ``mutual_information`` when the matching cannot be trusted. ``demons_iterations`` holds the
    steps per level, coarsest first, and ``demons_sigma`` the smoothing in mm.
    """
    center_lps = require_shared_frame(fixed_grid, moving_grid, tolerance_mm=frame_tolerance_mm)
    matched = spatial.match_intensities(moving, fixed) if histogram_match else moving
    pair = (fixed, fixed_grid, matched, moving_grid)
    transform = spatial.register(*pair, kind="rigid", metric=metric).matrix
    omega, translation, matrix = generator_from_rigid(transform, center_lps)
    displacement = spatial.register_deformable(
        *pair, transform, iterations=tuple(demons_iterations), smoothing_mm=demons_sigma
    )
    mask = foreground_mask(fixed)
    points, residual, n_in_ball = sample_residual(
        displacement,
        fixed_grid,
        matrix,
        mask=mask,
        ball_radius_mm=ball_radius_mm,
        center=center_lps,
        max_points=max_points,
        seed=seed,
    )
    out = PairRegistration(
        omega=vectors_to_ras(omega),
        translation=vectors_to_ras(translation),
        rigid_matrix=matrix_to_ras(matrix),
        points=vectors_to_ras(points),
        residual=vectors_to_ras(residual),
        center=vectors_to_ras(torch.as_tensor(center_lps, dtype=torch.float64)),
        n_foreground=int(mask.sum()),
        n_in_ball=n_in_ball,
    )
    norms = residual.norm(dim=1)
    centre = [round(float(c), 1) for c in out.center]
    stats = (out.n_foreground, n_in_ball, points.shape[0], float(norms.mean()))
    quantiles = robust_quantile(norms, (0.5, 0.95)).tolist()
    logger.info(
        "pair registered about RAS centre %s: |omega|=%.4f rad, |t|=%.2f mm; foreground %d, "
        "in ball %d, kept %d; residual mean/median/p95 = %.2f/%.2f/%.2f mm",
        *(centre, float(omega.norm()), float(translation.norm()), *stats, *quantiles),
    )
    return out
