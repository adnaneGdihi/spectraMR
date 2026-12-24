"""The acquired-line budget of a rung: core plane, line ranking and budget checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.infrastructure.physics.sampling.native_spec import masks
from spectramr.models.diffusion.acquired_line_budget import LineRanking

if TYPE_CHECKING:
    from torch import Tensor


def guaranteed_core_plane(self, image_shape: tuple[int, int], device: torch.device) -> Tensor:
    """``[1, 1, H, W]`` float: the bins every mask of this process keeps, any rung or draw.

    Read from the accelerator that builds the masks, so its rounding is the only one:
    its line core for a line family, its 2-D core (``guaranteed_core_points``) otherwise.
    Built once per shape and device.

    Raises:
        ValueError: the masks have no line axis (the accelerator says so).
        NotImplementedError: the family declares no guaranteed core.
    """
    from spectramr.models.diffusion.acquired_line_budget import lines_to_plane

    key = (int(image_shape[0]), int(image_shape[1]))
    slot = (*key, str(device))
    plane = self._core_planes.get(slot)
    if plane is not None:
        return plane
    from spectramr.infrastructure.physics.sampling import accelerator_core_kind

    accelerator = self.mask_generator._get_accelerator(self.mask_type).accelerator
    kind = accelerator_core_kind(accelerator)
    if kind == "points":
        plane = accelerator.guaranteed_core_points(key[0], key[1], device)[None, None].float()
    else:  # a family without a core raises NotImplementedError from the base class here
        lines = accelerator.guaranteed_core_lines(key[0], key[1], device)
        plane = lines_to_plane(lines[None], key, self.line_dim)
    self._core_planes[slot] = plane
    return plane


def acquired_lines(self, kspace: Tensor) -> Tensor | None:
    """``[B, N]`` acquired lines of a plane-last batch, or None without a line axis (#2160)."""
    from spectramr.core import acquired_lines as core_lines

    dim = self.line_dim
    return None if dim is None else core_lines.acquired_lines(kspace, dim)


def budgets_bins(self) -> bool:
    """Whether the masks are budgeted over acquired BINS: a 2-D grid family.

    A family without a line axis whose accelerator tops its draw up to the sample budget
    (``enforces_sample_budget``) is a grid pattern. Radial and spiral define their own
    support from a trajectory and are not budgeted here.
    """
    return self.line_dim is None and not self.trajectory_family


def trajectory_family(self) -> bool:
    """Whether the accelerator's trajectory defines its own support (radial, spiral)."""
    inner = self.mask_generator._get_accelerator(self.mask_type).accelerator
    return not bool(getattr(inner, "enforces_sample_budget", True))


def acquired_support(self, kspace: Tensor) -> Tensor | None:
    """The support the budget counts R over: ``[B, N]`` lines, ``[B, H * W]`` bins, or None.

    Lines for a line family (:meth:`acquired_lines`), the axis-free acquired bins for a
    2-D grid family (:attr:`budgets_bins`), None for a trajectory family.
    """
    if not self._budgeted():
        return None
    if self.budgets_bins:
        from spectramr.models.diffusion.acquired_line_budget import acquired_bins_of

        return acquired_bins_of(kspace)
    return self.acquired_lines(kspace)


def _budgeted(self) -> bool:
    """Whether the family's ladder scales with the acquired lines (a fixed block does not)."""
    inner = self.mask_generator._get_accelerator(self.mask_type).accelerator
    return bool(getattr(inner, "acquired_line_budget", True))


def _budget_strict(self) -> bool:
    """A discrete ``step`` ladder keeps distinct rungs at distinct budgets."""
    accelerator = self.mask_generator._get_accelerator(self.mask_type).accelerator
    return str(getattr(accelerator, "acceleration_schedule", "")) == "step"


def _line_ranking(self, image_shape: tuple[int, int]) -> Any:
    """The fixed ranking of this plane's full-support cascade, built once per shape.

    Over lines for a line family, over the ``H * W`` bins for a 2-D grid family.
    """
    key = (int(image_shape[0]), int(image_shape[1]))
    ranking = self._line_rankings.get(key)
    if ranking is None:
        bins = self.line_dim is None
        across = -2 if self.line_dim == -1 else -1
        # Pinned to the configured seed and nesting: a dynamic training draw calls this
        # with the accelerator on a per-sample seed, and the cache outlives that draw.
        accelerator = self.mask_generator._get_accelerator(self.mask_type)
        inner: Any = accelerator.accelerator
        held_seed = getattr(inner, "seed", None)
        held_enforce = getattr(accelerator, "enforce_nested", False)
        try:
            inner.seed = self.seed
            accelerator.enforce_nested = self.enforce_nested
            cascade = torch.stack([self.mask_at(t, key) for t in range(self.num_timesteps)])
        finally:
            inner.seed = held_seed
            accelerator.enforce_nested = held_enforce
        strict = self._budget_strict()
        if bins:
            ranked = masks.rank_bins(cascade.cpu(), strict=strict, core=self._points_core(key))
        else:
            ranked = masks.rank_lines(cascade.any(dim=across).cpu(), strict=strict)
        ranking = self._line_rankings[key] = LineRanking(*ranked, strict)
    return ranking


def _ranking_on(self, ranking: Any, key: tuple[int, int], device: torch.device) -> LineRanking:
    """The ranking on ``device``, copied there once per shape and device."""
    slot = (key, str(device))
    moved = self._ranking_devices.get(slot)
    if moved is None:
        moved = self._ranking_devices[slot] = ranking.on(device)
    return moved


def _points_core(self, key: tuple[int, int]) -> Tensor | None:
    """``[H * W]`` bool: the family's ``guaranteed_core_points`` on CPU, or None without one."""
    from spectramr.infrastructure.physics.sampling import accelerator_core_kind

    inner = self.mask_generator._get_accelerator(self.mask_type).accelerator
    if accelerator_core_kind(inner) != "points":
        return None
    return inner.guaranteed_core_points(key[0], key[1], torch.device("cpu")).reshape(-1).bool()


def _budget_core(self, ranking: Any, key: tuple[int, int]) -> tuple[Tensor, int, int]:
    """``(core [N] bool on CPU, core size, top-rung kept count)`` of one plane shape.

    The core is the accelerator's ``guaranteed_core_lines`` when the family declares
    one, the box the coil-map anchor reads; otherwise the ranking's core: the run
    through the centre line at the top rung, or over bins the family's
    ``guaranteed_core_points`` (ranked first by :func:`rank_bins`).
    Host reads once per shape.
    """
    cached = self._budget_cores.get(key)
    if cached is None:
        from spectramr.infrastructure.physics.sampling import guaranteed_core_kind

        if self.line_dim is not None and guaranteed_core_kind(self.mask_type) == "lines":
            inner = self.mask_generator._get_accelerator(self.mask_type).accelerator
            core = inner.guaranteed_core_lines(key[0], key[1], torch.device("cpu"))
        else:  # a 2-D ranking carries the points core it was ranked with
            core = ranking.core.cpu()
        cached = (core, int(core.sum()), int(ranking.kept[-1]))
        self._budget_cores[key] = cached
    return cached


def _budget_core_on(self, ranking: Any, key: tuple[int, int], device: torch.device) -> Tensor:
    """The budget core on ``device``, copied there once per shape and device."""
    slot = (key, str(device))
    core = self._budget_core_devices.get(slot)
    if core is None:
        core = self._budget_core_devices[slot] = self._budget_core(ranking, key)[0].to(device)
    return core


def check_core_budget(self, min_acquired: int, image_shape: tuple[int, int]) -> None:
    """Refuse a declared acquired-line count the ladder's budget cannot hold.

    Read from ``data.acquisition.acquired_pe_lines`` before the first step, once per
    declared count, so the sparsest declared scan is refused even when the first batch
    is a denser one. Refuses a top-rung budget that cuts the ACS core, and a strict
    ladder that cannot keep its distinct rungs at strictly decreasing counts.
    """
    if not self._budgeted():
        return
    key = (int(image_shape[0]), int(image_shape[1]))
    ranking = self._line_ranking(key)
    n_core = self._budget_core(ranking, key)[1]
    defect = masks.core_budget_defect(
        n_core, ranking.kept, ranking.num_lines, int(min_acquired), strict=ranking.strict
    )
    if defect is not None:
        raise ValueError(f"{defect} (R={self.max_accel:g}) (#2160).")


def _check_core_fits(
    self, ranking: Any, acquired: Tensor, key: tuple[int, int], rows: Tensor | None = None
) -> None:
    """Assert, every batch, that each sample acquires its core and the budget holds the ladder.

    Device-side: ``torch._assert_async`` fails the step without a host read. A core
    larger than the top rung's budget would be cut by the budget, and the declared
    ACS would not survive; the fix is a smaller ``undersampling.min_center_fraction``.
    A strict ladder whose distinct rungs cannot keep strictly decreasing counts within
    the sample's acquired set is refused too.
    """
    _, n_core, top = self._budget_core(ranking, key)
    core = self._budget_core_on(ranking, key, acquired.device)
    kept = self._ranking_on(ranking, key, acquired.device).kept
    n_acquired = acquired.sum(-1)
    table = masks.acquired_budget(kept, n_acquired, ranking.num_lines, strict=ranking.strict)
    fits = ~(core[None] & ~acquired).any(-1) & (table[:, -1] > n_core) & (table[:, 0] <= n_acquired)
    if rows is not None:
        fits = fits | ~rows
    unit = "bin" if self.line_dim is None else "line"
    # CUDA caps an async-assert message at 255 characters.
    message = (
        f"{n_core}-{unit} ACS core off the acquired support or not below the top budget "
        f"round({top}*n_acq/{ranking.num_lines}), or too few acquired for distinct rungs "
        f"(R={self.max_accel:g}). Lower undersampling.min_center_fraction or the rung count (#2160)."
    )
    try:
        torch._assert_async(fits.all(), message)
    except RuntimeError as exc:  # raised here on CPU; an accelerator asserts on device
        raise ValueError(message) from exc
