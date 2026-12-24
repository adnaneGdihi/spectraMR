"""Read-only ladder reports of an off-grid prefix process (mixin)."""

from __future__ import annotations

from torch import Tensor

from spectramr.models.diffusion.offgrid_prefix_constants import inert_rungs


class OffGridLadderReportsMixin:
    """The ladder and mask reports the audits read; every attribute comes from the host class."""

    def describe_ladder(self, image_shape: tuple[int, int]) -> list[tuple[int, float, float, int]]:
        """``(t, R_nominal, R_effective, units_kept)`` for the trajectory ladder (#2114)."""
        del image_shape  # the trajectory fixes the matrix size at construction
        return [
            (t, float(self.acceleration_range[t]), self.total_units / int(kept), int(kept))
            for t, kept in enumerate(self.units_per_rung)
        ]

    def inert_step_report(self, image_shape: tuple[int, int] | None = None) -> list[int]:
        """Rungs whose prefix budget equals the previous rung's."""
        del image_shape
        return inert_rungs(self.units_per_rung.tolist())

    def nesting_leak_report(
        self, image_shape: tuple[int, int] | None = None, *, raw: bool = False
    ) -> list[dict]:
        """Samples re-acquired after being dropped -- empty for an ordered prefix."""
        del image_shape, raw
        masks = self.sample_masks > 0
        added = (masks[1:] & ~masks[:-1]).sum(dim=1).tolist()
        return [
            {"timestep": t + 1, "reintroduced_samples": int(n)} for t, n in enumerate(added) if n
        ]

    def mask_at(self, t: int, image_shape: tuple[int, int]) -> Tensor:
        """Boolean ``[H, W]`` grid coverage at rung ``t``, so the ladder audits read the trajectory."""
        if tuple(int(s) for s in image_shape) != self.im_size:
            raise ValueError(
                f"image_shape {tuple(image_shape)} is not the trajectory's {self.im_size}."
            )
        return self.grid_coverage[int(t)] > 0

    def sample_mask_at(self, t: int) -> Tensor:
        """The ``[N]`` sample mask at rung ``t`` -- the acquisition's real support."""
        return self.sample_masks[int(t)]
