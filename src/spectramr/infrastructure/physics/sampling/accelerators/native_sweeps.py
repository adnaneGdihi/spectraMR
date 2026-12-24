"""Trajectory, Poisson-disc and alternating-axis families drawn by ``spectramr_io.masks``."""

from typing import Any

from spectramr.infrastructure.physics.trajectory_ladder import validate_ladder_reachable

from ..constants import MAX_ACCELERATION
from ..native_spec import native_mask
from .base import KSpaceAccelerator


class RadialKSpaceAccelerator(KSpaceAccelerator):
    """Golden-angle radial: each rung keeps the first k spokes of one ordering plus a fixed ACS core.

    Serves both the ``radial`` and the ``golden_angle`` registry keys.
    """

    native_family = "radial"
    enforces_sample_budget = False
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        validate_ladder_reachable(self, "radial")


class SpiralKSpaceAccelerator(KSpaceAccelerator):
    """Golden-angle spiral: each rung keeps a prefix of one interleave sequence plus a fixed ACS core."""

    native_family = "spiral"
    enforces_sample_budget = False
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        num_turns: float = 4.0,
        samples_per_arm: int = 1024,
        center_fraction: float = 0.0325,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        if num_turns <= 0 or samples_per_arm < 1:
            msg = f"num_turns and samples_per_arm must be positive, got {num_turns}, {samples_per_arm}"
            raise ValueError(msg)
        self.num_turns = float(num_turns)
        self.samples_per_arm = int(samples_per_arm)
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        validate_ladder_reachable(self, "spiral")


class PoissonDiskKSpaceAccelerator(KSpaceAccelerator):
    """Blue-noise Poisson-disc points of one fixed master pattern, truncated per rung."""

    native_family = "poisson_disk"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        min_radius: int = 2,
        min_density: float = 0.0,
        max_density: float = 1.0,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.min_radius = max(1, min_radius)
        self.min_density = max(0.0, min(min_density, 1.0))
        self.max_density = max(self.min_density, min(max_density, 1.0))
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        self.seed = seed


class MultiMaskAccelerator(KSpaceAccelerator):
    """``uniform_cartesian`` along ``y`` at even timesteps and ``x`` at odd ones."""

    native_family = "multi_mask"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int = 1000,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.08,
        seed: int | None = None,
        **kwargs: Any,
    ):
        if "line_axis" in kwargs or "mask_direction" in kwargs:
            declared = kwargs.get("mask_direction") or kwargs.get("line_axis")
            raise ValueError(
                f"multi_mask alternates between both k-space axes, so it cannot honour a single "
                f"declared direction ({declared!r}). Remove `mask_direction` from the "
                f"undersampling block, or choose an acceleration_type that samples along one "
                f"axis (equispaced, variable_density_1d, ...)."
            )
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.center_fraction = center_fraction
        self.seed = seed
