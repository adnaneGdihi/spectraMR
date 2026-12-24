"""2-D point families drawn by ``spectramr_io.masks``: declared kwargs, validation and cores."""

import math
from typing import Any

import torch

from ..center_floor import centre_out_prefix, smallest_rung_budget
from ..constants import MAX_ACCELERATION
from ..native_spec import native_mask
from .base import KSpaceAccelerator


def _disc(height: int, width: int, core_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(radius [H * W], in_core [H * W])`` of the centred disc of ``core_fraction`` of k-space."""
    rows = torch.arange(height, dtype=torch.float32) - height // 2
    cols = torch.arange(width, dtype=torch.float32) - width // 2
    radius = torch.sqrt(rows[:, None] ** 2 + cols[None, :] ** 2).flatten()
    return radius, radius <= math.sqrt(max(height * width * core_fraction, 1.0) / math.pi)


class RandomCartesianKSpaceAccelerator(KSpaceAccelerator):
    """One centre-out ranking (ACS disc, then uniform scores) truncated by budget."""

    native_family = "random_cartesian"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        min_center_fraction: float | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            num_timesteps, max_acceleration, min_center_fraction=min_center_fraction, **kwargs
        )
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        self.min_center_fraction = (
            self.center_fraction if min_center_fraction is None else float(min_center_fraction)
        )
        # The implicit floor mirrors the ACS, so only a declared one is checked against the budget.
        self.declared_min_center_fraction = min_center_fraction
        self.seed = seed
        if self.min_center_fraction > self.center_fraction:
            raise ValueError(
                f"min_center_fraction ({self.min_center_fraction}) exceeds center_fraction "
                f"({self.center_fraction}). The ACS shrinks as acceleration rises, so the floor "
                "cannot be above the ceiling."
            )

    def guaranteed_core_points(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """``[H, W]`` bool: the ACS disc every rung keeps, refused when the smallest rung cannot hold it."""
        disc = _disc(height, width, self._guaranteed_core_fraction(self.center_fraction))[1]
        smallest = smallest_rung_budget(self, height * width)
        if int(disc.sum()) > smallest:
            raise ValueError(
                f"random_cartesian's {int(disc.sum())}-bin ACS disc exceeds the smallest rung's "
                f"{smallest}-bin budget, so no disc is kept at every rung. "
                "Lower min_center_fraction."
            )
        return disc.reshape(height, width).to(device)


class LinearKSpaceAccelerator(KSpaceAccelerator):
    """A centred patch plus a seeded random fill to the rung's budget."""

    native_family = "linear"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        base_acceleration: float = 1.0,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.base_acceleration = max(1.0, base_acceleration)
        self.center_fraction = center_fraction
        self.seed = seed


class NestedKSpaceAccelerator(KSpaceAccelerator):
    """A centred patch plus the prefix of one fixed permutation."""

    nested_by_construction = True
    native_family = "nested"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        seed: int | None = None,
        center_fraction: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.seed = seed
        self.center_fraction = center_fraction


class VariableDensityKSpaceAccelerator(KSpaceAccelerator):
    """A centred ACS disc, then a Gumbel-top-K draw from a radial density; one nested ranking."""

    core_needs_floor = True
    native_family = "variable_density"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        density_power: float = 2.0,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.density_power = density_power
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        self.seed = seed

    def guaranteed_core_points(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """``[H, W]`` bool: the disc's centre-out prefix of the smallest rung's budget."""
        self._require_core_floor()
        total = height * width
        smallest = smallest_rung_budget(self, total)
        radius, in_core = _disc(height, width, self._guaranteed_core_fraction(self.center_fraction))
        core = torch.nonzero(in_core, as_tuple=False).flatten()
        return centre_out_prefix(core, radius, smallest, total).reshape(height, width).to(device)


class FractionalVariableDensityAccelerator(VariableDensityKSpaceAccelerator):
    """Variable density over a fractional ladder ``[min_acceleration, max_acceleration]``."""

    def __init__(
        self,
        num_timesteps: int,
        min_acceleration: float = 1.5,
        max_acceleration: float = 8.0,
        density_power: float = 2.0,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        **kwargs: Any,
    ):
        min_acceleration = max(1.0, min_acceleration)
        max_acceleration = max(min_acceleration, max_acceleration)
        super().__init__(
            num_timesteps=num_timesteps,
            max_acceleration=max_acceleration,
            density_power=density_power,
            center_fraction=center_fraction,
            seed=seed,
            **kwargs,
        )
        self.min_acceleration = min_acceleration

    @property
    def base_acceleration(self) -> float:
        return self.min_acceleration


class VDCartesian2DGaussianAccelerator(KSpaceAccelerator):
    """A centred ACS patch, then bins drawn from a separable Gaussian density."""

    core_needs_floor = True
    native_family = "variable_density_2d_gaussian"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        sigma_scaling: float = 0.25,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.center_fraction = center_fraction
        self.sigma_scaling = sigma_scaling
        self.seed = seed

    def guaranteed_core_points(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """``[H, W]`` bool: the ACS patch's centre-out prefix of the smallest rung's budget."""
        self._require_core_floor()
        total = height * width
        core_fraction = self._guaranteed_core_fraction(self.center_fraction)
        smallest = smallest_rung_budget(self, total, core_fraction)
        patch = torch.zeros((1, height, width))
        self._apply_center_patch(patch, core_fraction)
        acs = torch.nonzero(patch.flatten() > 0, as_tuple=False).flatten()
        radius = _disc(height, width, 0.0)[0]
        return centre_out_prefix(acs, radius, smallest, total).reshape(height, width).to(device)


class VDCartesianCAVAAccelerator(KSpaceAccelerator):
    """A centred patch, then bins ranked by an exponential radial density."""

    native_family = "variable_density_cava"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.center_fraction = center_fraction
        self.seed = seed


class LowPassAccelerator(KSpaceAccelerator):
    """A shrinking centred low-pass patch."""

    native_family = "low_pass"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        self.center_fraction = center_fraction


class LearnedPatternAccelerator(KSpaceAccelerator):
    """A mask read from ``pattern_path`` (``.npy``/``.npz``); without one the draw raises."""

    native_family = "learned_pattern"
    required_kwargs = ("pattern_path",)
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        pattern_path: str | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        if not pattern_path:
            raise ValueError("learned_pattern needs pattern_path (a .npy or .npz mask)")
        self.pattern_path = pattern_path
        self.seed = seed
