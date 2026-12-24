"""The ladder counted over the lines a scan acquired."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor


def _acquired_ladder_defects(
    self,
    image_shape: tuple[int, int],
    count: int,
    support_dim: int,
    per_rung: dict[float, tuple[int, float, int]],
    tolerance: float,
) -> list[str]:
    """:meth:`declared_ladder_defects` on a scan that acquired ``count`` lines."""
    where = f"at {count} acquired lines"
    try:
        ladder = self.ladder_over_acquired(image_shape, count, support_dim)
    except ValueError as exc:  # the core-fit refusal the run would raise
        return [f"{where}: {exc}"]
    defects: list[str] = []
    outside = sorted({t for t, _, _, _, out in ladder if out})
    # A trajectory family (radial, spiral) defines its own support and is not budgeted.
    if outside and not self.trajectory_family:
        defects.append(
            f"{where}: the masks at t={outside} keep never-acquired bins, so R is not "
            f"counted over the acquired support (family {self.mask_type!r} is not budgeted)"
        )
    by_kept: dict[int, list[float]] = {}
    for nom, (t, _, _) in per_rung.items():
        _, _, eff, kept, _ = ladder[t]
        by_kept.setdefault(kept, []).append(nom)
        if nom > 1.0 and abs(eff - nom) / nom > tolerance:
            defects.append(
                f"{where}: declared rung R={nom:g} realises R={eff:.2f} at t={t} "
                f"(off by {abs(eff - nom) / nom:.0%} > {tolerance:.0%})"
            )
    full = {nom: kept for nom, (_, _, kept) in per_rung.items()}
    for kept, rungs in sorted(by_kept.items()):
        if len({full[r] for r in rungs}) > 1:
            defects.append(
                f"{where}: declared rungs R={sorted(rungs)} keep the same {kept}-bin budget"
            )
    return defects


def ladder_over_acquired(
    self, image_shape: tuple[int, int], count: int, support_dim: int = -1
) -> list[tuple[int, float, float, int, bool]]:
    """:meth:`describe_ladder` on a scan that acquired ``count`` lines along ``support_dim``.

    Returns ``(t, R_nominal, R_over_acquired, bins_kept, keeps_unacquired)`` per
    timestep, from the production path (:meth:`cascade_batch_masks` with the support).
    The support is a centred run of ``count`` lines, M4Raw's partial phase FOV.

    Raises:
        ValueError: the ladder's top budget cannot hold the ACS core at ``count``.
    """
    from spectramr.models.diffusion.acquired_line_budget import lines_to_plane

    h, w = image_shape
    n = w if support_dim == -1 else h
    lines = torch.zeros(1, n, dtype=torch.bool)
    lo = (n - count) // 2
    lines[:, lo : lo + count] = True
    plane = lines_to_plane(lines, image_shape, support_dim)
    acquired = self.acquired_support(plane)
    accelerator = self.mask_generator._get_accelerator(self.mask_type)
    support = (plane[0, 0] > 0).flatten()
    num_t = self.num_timesteps
    rows = None if acquired is None else acquired.expand(num_t, -1)
    # Every rung in one batched call: one row per timestep over the same support.
    masks = (
        self.cascade_batch_masks(
            torch.arange(num_t), image_shape, torch.device("cpu"), acquired=rows
        )[:, 0].flatten(1)
        > 0
    )
    kept = (masks & support).sum(-1).clamp_min(1).tolist()
    outside = (masks & ~support).any(-1).tolist()
    n_support = int(support.sum())
    return [
        (
            t,
            float(accelerator.get_acceleration_factor(t)),
            n_support / kept[t],
            kept[t],
            outside[t],
        )
        for t in range(num_t)
    ]


def mask_at(self, t: int, image_shape: tuple[int, int]) -> Tensor:
    """The validation-path kept-set at one timestep, as a boolean ``[H, W]``.

    The fixed-seed generator, never ``q_sample`` — the same path
    :meth:`describe_ladder` and :meth:`_cascade_masks` take, so a caller
    reasoning about the reverse trajectory sees the cascade validation
    actually reverse-samples (``enable_dynamic_mask`` randomisation applies
    to training draws only). Single-timestep primitive so a consumer that
    needs a handful of rungs does not rebuild the whole ladder.
    """
    h, w = image_shape
    # `device=` is load-bearing, not tidiness. The memoised cascade in
    # `generate_batch_masks` is gated on BOTH the timestep tensor and the
    # generator being off-CPU (kspace_masks.py: "a host-side table would
    # need the index moved back, reintroducing this very sync"), so a bare
    # `torch.tensor([t])` lands on CPU and misses the table every call --
    # rebuilding the mask instead of indexing one. The attribution path
    # calls this once per scheduled step, per rung, per batch, and the
    # cache's own note records a Scalene profile charging 24.24% of a run
    # to the host copy it exists to avoid.
    mask = self.mask_generator.generate_batch_masks(
        batch_size=1,
        timesteps=torch.tensor([int(t)], device=self.mask_generator.device),
        image_shape=(h, w),
        pattern=self.mask_type,
    )
    return mask[0, 0].bool()


def realised_r_over_acquired(
    self, image_shape: tuple[int, int], counts: Sequence[int]
) -> dict[int, list[float]]:
    """Realised R per rung for each acquired line count, for provenance. Host-side."""
    from spectramr.models.diffusion.acquired_line_budget import realised_acceleration

    return realised_acceleration(self._line_ranking(image_shape), [int(c) for c in counts])
