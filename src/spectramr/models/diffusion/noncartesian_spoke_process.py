"""Cold-diffusion forward process for a golden-angle radial acquisition.

The grid process degrades by deleting Cartesian bins; this one degrades by
deleting whole spokes from a fixed off-grid trajectory. The two share the rung
ladder -- rung ``t`` keeps ``round(S_full / R_t)`` spokes for the same ``R_t``
the Cartesian arms use -- so per-timestep curves stay comparable across the
cohort without re-indexing.

Golden-angle ordering is what makes that free: consecutive spokes are separated
by the golden angle, so any prefix is both near-uniform in angle and a subset of
every longer prefix. The nesting cold diffusion requires (``M_{t+1}`` subset of
``M_t``) therefore holds by construction rather than by coercion.

The prefix machinery (masks, coverage, the least-squares ``q_sample``, the reverse
loop's reveal masks) lives in :class:`OffGridPrefixProcess`; this module owns only the
trajectory, its density weights and the spoke budget.
"""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.models.diffusion.offgrid_prefix_process import OffGridPrefixProcess

__all__ = ["NonCartesianSpokeProcess"]


class NonCartesianSpokeProcess(OffGridPrefixProcess):
    """Degrade by dropping golden-angle spokes instead of Cartesian bins."""

    unit_name = "spoke"
    budget_knob = "num_spokes"

    def __init__(
        self,
        *,
        num_spokes: int = 256,
        samples_per_spoke: int = 256,
        density_compensation: str = "radial",
        **kwargs,
    ) -> None:
        if num_spokes < 1 or samples_per_spoke < 1:
            raise ValueError(
                f"num_spokes and samples_per_spoke must be >= 1, got "
                f"{num_spokes} and {samples_per_spoke}"
            )
        self.num_spokes = int(num_spokes)
        self.samples_per_spoke = int(samples_per_spoke)
        self.density_compensation = str(density_compensation)
        self.total_units = self.num_spokes
        self.samples_per_unit = self.samples_per_spoke
        super().__init__(**kwargs)

    @property
    def spokes_per_rung(self) -> Tensor:
        """Spokes retained at each rung."""
        return self.units_per_rung

    def _build_trajectory(self) -> Tensor:
        """``[2, S * N]`` golden-angle spokes, spoke-major so a prefix is a spoke set."""
        from spectramr.infrastructure.physics.nufft_ops import GoldenAngleTrajectory

        return (
            GoldenAngleTrajectory(self.im_size, self.num_spokes, self.samples_per_spoke)
            .generate(num_frames=1)
            .squeeze(0)
        )

    def _dcf_identity(self) -> dict:
        return {"density_compensation": self.density_compensation}

    def _build_dcf(self, traj: Tensor, sample_masks: Tensor) -> Tensor:
        """``[N]`` density weights for the full trajectory, the CG preconditioner of every rung."""
        del sample_masks
        if self.density_compensation == "radial":
            from spectramr.infrastructure.physics.gridding import RadialDCF

            return RadialDCF(self.num_spokes, self.samples_per_spoke).forward(traj.transpose(0, 1))
        if self.density_compensation == "iterative":
            raise ValueError(
                "density_compensation='iterative' is not usable here yet. This "
                "process builds ONE density map for the full trajectory and "
                "preconditions every rung's least-squares solve with it, which "
                "holds for 'radial' -- uniformly thinning the angular spokes of a "
                "ramp filter rescales it -- and not for the iterative solution, "
                "which would have to be re-solved per rung against that rung's "
                "own spoke set. Use 'radial', or extend this to hold one "
                "iterative solve per rung."
            )
        raise ValueError(
            f"Unknown density_compensation {self.density_compensation!r}; "
            f"expected 'radial' or 'iterative'."
        )

    def _prefix_budget(self) -> Tensor:
        """Spokes retained at each rung: ``round(num_spokes / R)`` for the declared ladder.

        Read from ``acceleration_range`` directly, never a linear ramp between 1 and
        ``max_accel``, which reports an R the arm did not declare (#2114).
        A repeated budget is the inert-rung defect (#1155); the base raises on it.
        """
        accel = torch.tensor(self.acceleration_range, dtype=torch.float64)
        budget = torch.round(self.num_spokes / accel.clamp_min(1.0))
        return budget.clamp(1, self.num_spokes).to(torch.long)
