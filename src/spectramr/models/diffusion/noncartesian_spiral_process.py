"""Cold-diffusion forward process for a golden-angle spiral acquisition.

Rung ``t`` keeps the first ``round(N / R_t)`` samples of a fixed golden-angle spiral, ordered
interleave by interleave, so a rung's last interleave is truncated part-way and every budget is
hit exactly (the unit is one sample, as in ``golden_spiral_ordering``). The ladder is the
cohort's, so per-timestep curves stay comparable with the Cartesian and radial arms.

A truncated interleave breaks the rotational symmetry a closed-form spiral density assumes, so
each rung's density weights are a Pipe-Menon solve over that rung's own sample set, done once
at construction and held as a ``[T, N]`` buffer.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from spectramr.core.native_extension import extension_version
from spectramr.models.diffusion.offgrid_prefix_process import OffGridPrefixProcess

__all__ = ["NonCartesianSpiralProcess"]

#: Readout samples per Nyquist step when the arm does not set ``samples_per_interleave``; the
#: rim step of the generator's spiral is ~0.91 grid cells at exactly pi * N * turns samples.
_READOUT_MARGIN = 1.1
#: Fixed-point steps of the Pipe-Menon solve (the iteration count of the dense solver it replaced).
_DCF_ITERATIONS = 25


class NonCartesianSpiralProcess(OffGridPrefixProcess):
    """Degrade by truncating a golden-angle spiral at a per-rung sample budget."""

    unit_name = "sample"
    budget_knob = "num_interleaves * samples_per_interleave"

    def __init__(
        self,
        *,
        num_interleaves: int = 16,
        num_turns: float | None = None,
        samples_per_interleave: int | None = None,
        im_size: tuple[int, int] = (256, 256),
        **kwargs,
    ) -> None:
        if int(num_interleaves) < 1:
            raise ValueError(f"num_interleaves must be >= 1, got {num_interleaves!r}")
        self.num_interleaves = int(num_interleaves)
        side = max(int(im_size[0]), int(im_size[1]))
        # Default: successive turns of the full trajectory sit one grid cell apart at the rim.
        self.num_turns = float(
            num_turns if num_turns is not None else math.ceil(side / 2 / self.num_interleaves)
        )
        if self.num_turns <= 0:
            raise ValueError(f"num_turns must be > 0, got {num_turns!r}")
        self.samples_per_interleave = int(
            samples_per_interleave
            if samples_per_interleave is not None
            else math.ceil(_READOUT_MARGIN * math.pi * side * self.num_turns)
        )
        if self.samples_per_interleave < 2:
            raise ValueError(f"samples_per_interleave must be >= 2, got {samples_per_interleave!r}")
        self.samples_per_unit = 1
        self.total_units = self.num_interleaves * self.samples_per_interleave
        super().__init__(im_size=im_size, **kwargs)

    def _build_trajectory(self) -> Tensor:
        """``[2, A * S]`` golden-angle interleaves, interleave-major so a prefix is a sample set."""
        from spectramr.infrastructure.physics.trajectories import TrajectoryFactory

        traj, _ = TrajectoryFactory.get_spiral_trajectory(
            im_size=self.im_size,
            num_arms=self.num_interleaves,
            num_turns=self.num_turns,
            samples_per_arm=self.samples_per_interleave,
            golden_angle=True,
        )
        self._check_readout_nyquist(traj)
        return traj

    def _grid_cells(self, traj: Tensor) -> Tensor:
        """``traj`` from radians to grid cells (row 0 on H, row 1 on W)."""
        scale = torch.tensor(self.im_size, dtype=traj.dtype).view(2, 1) / (2.0 * math.pi)
        return traj * scale

    def _check_readout_nyquist(self, traj: Tensor) -> None:
        """Raise if any readout step exceeds one grid cell (1/FOV) along either axis."""
        cells = self._grid_cells(traj).view(2, self.num_interleaves, self.samples_per_interleave)
        step = cells.diff(dim=-1).abs().amax(dim=(1, 2))
        if bool((step > 1.0).any()):
            needed = math.ceil(self.samples_per_interleave * float(step.max()))
            raise ValueError(
                f"The spiral readout steps {float(step.max()):.3f} grid cells between samples "
                f"(H axis {float(step[0]):.3f}, W axis {float(step[1]):.3f}); above 1 the "
                f"readout aliases the {self.im_size[0]}x{self.im_size[1]} field of view. Raise "
                f"samples_per_interleave to at least {needed} or lower num_turns "
                f"({self.num_turns:g})."
            )

    def _dcf_identity(self) -> dict:
        return {
            "solver": "nufft2d_prefix_dcf",
            "iterations": _DCF_ITERATIONS,
            "device": self._dcf_device().type,
            "spectramr_io": extension_version(),
        }

    def _dcf_device(self) -> torch.device:
        """The run's device (``mask_device``, resolved by the generator); the host when none was given."""
        return self.mask_device if self.mask_device is not None else torch.device("cpu")

    def _build_dcf(self, traj: Tensor, sample_masks: Tensor) -> Tensor:
        """``[T, N]`` Pipe-Menon weights, one solve per rung against that rung's prefix."""
        from spectramr.infrastructure.physics.nufft import dispatch

        device = self._dcf_device()
        kept = sample_masks.sum(dim=1).round().long()
        dcf = dispatch.prefix_dcf("native", traj.to(device), self.im_size, kept, iterations=_DCF_ITERATIONS)
        return dcf.cpu()

    def measurement_estimate_record(self) -> dict:
        return {
            **super().measurement_estimate_record(),
            "dcf": {"solver": "nufft2d_prefix_dcf", "device": self._dcf_device().type},
        }

    def _prefix_budget(self) -> Tensor:
        """Samples kept per rung: ``round(N / R)`` for the declared ladder (never interpolated)."""
        accel = torch.tensor(self.acceleration_range, dtype=torch.float64)
        budget = torch.round(self.total_units / accel.clamp_min(1.0))
        return budget.clamp(1, self.total_units).to(torch.long)
