"""Phase-encode line families drawn by ``spectramr_io.masks``: declared kwargs, validation and cores."""

from typing import Any, Literal

import torch

from ..center_floor import centre_out_prefix, smallest_rung_budget
from ..constants import MAX_ACCELERATION
from ..native_spec import native_mask
from .base import KSpaceAccelerator


def _require_axis(line_axis: object) -> None:
    if line_axis not in ("y", "x"):
        raise ValueError(f"line_axis must be 'y' or 'x' (got {line_axis!r})")


class UniformCartesianKSpaceAccelerator(KSpaceAccelerator):
    """A centred ACS band plus a seeded random fill of whole lines."""

    native_family = "uniform_cartesian"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        base_acceleration: float = 1.0,
        center_fraction: float = 0.0325,
        line_axis: Literal["y", "x"] = "y",
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        _require_axis(line_axis)
        self.base_acceleration = max(1.0, base_acceleration)
        self.center_fraction = center_fraction
        self.line_axis = line_axis
        self.seed = seed


class VDCartesian1DAccelerator(KSpaceAccelerator):
    """A centred ACS band plus lines drawn from a 1-D variable-density PDF."""

    native_family = "variable_density_1d"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        center_fraction: float = 0.0325,
        line_axis: Literal["y", "x"] = "y",
        density_power: float = 2.0,
        seed: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        _require_axis(line_axis)
        self.center_fraction = center_fraction
        self.line_axis = line_axis
        self.density_power = density_power
        self.seed = seed


class PartialFourierKSpaceAccelerator(KSpaceAccelerator):
    """A fixed centred block of ``pf_fraction`` of the lines."""

    enforces_sample_budget = False
    native_family = "partial_fourier"
    acquired_line_budget = False
    max_supported_acceleration = 2.0
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = 2.0,
        center_fraction: float = 0.0325,
        pf_fraction: float = 0.75,
        line_axis: Literal["y", "x"] = "y",
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        if not 0.5 <= pf_fraction <= 1.0:
            raise ValueError("Partial Fourier fraction (pf_fraction) must be between 0.5 and 1.0")
        _require_axis(line_axis)
        self.center_fraction = center_fraction
        self.pf_fraction = pf_fraction
        self.line_axis = line_axis

    @property
    def realised_acceleration(self) -> float:
        """``1 / pf_fraction``: what the block realises whatever the ladder declares."""
        return 1.0 / self.pf_fraction


class DensityNestedKSpaceAccelerator(KSpaceAccelerator):
    """One density, one Gumbel draw, one truncation: nested variable-density sampling."""

    nested_by_construction = True
    enforces_sample_budget = False
    native_family = "density_nested"
    get_acceleration_mask = native_mask

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = MAX_ACCELERATION,
        density_power: float = 2.0,
        center_fraction: float = 0.0325,
        seed: int | None = None,
        line_axis: Literal["y", "x"] | None = None,
        **kwargs: Any,
    ):
        super().__init__(num_timesteps, max_acceleration, **kwargs)
        if line_axis is not None:
            _require_axis(line_axis)
        if density_power < 0.0:
            raise ValueError(f"density_power must be non-negative (got {density_power})")
        self.density_power = density_power
        self.center_fraction = max(0.0, min(center_fraction, 0.5))
        self.seed = seed
        self.line_axis = line_axis

    @property
    def core_fraction(self) -> float:
        """Fraction of k-space guaranteed sampled at every rung (the floor, else the nominal ACS)."""
        return self._guaranteed_core_fraction(self.center_fraction)

    def guaranteed_core_lines(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """The centre-out core of the ranking, cut by the smallest rung's line budget."""
        if self.line_axis is None:
            raise ValueError(
                "density_nested has a line core only with a line_axis (mask_direction)."
            )
        num_lines = height if self.line_axis == "y" else width
        radius = (torch.arange(num_lines, dtype=torch.float32) - num_lines // 2).abs()
        # A contiguous band of lines, so the fraction is a width not an area.
        core = torch.nonzero(radius <= max(num_lines * self.core_fraction, 1.0) / 2.0).flatten()
        smallest = smallest_rung_budget(self, num_lines)
        return centre_out_prefix(core, radius, smallest, num_lines).to(device)
