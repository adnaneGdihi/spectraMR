"""The ACS floor: current width, guaranteed core and build-time validation."""

import torch

from spectramr.core.rank_select import argsort


def _guaranteed_core_fraction(self, center_fraction: float) -> float:
    """The centred fraction a *fixed-ranking* family must keep at every rung.

    A family that ranks k-space ONCE and truncates by budget has
    exactly one guaranteed core for the whole cascade, and its width is
    decided at the HIGHEST acceleration -- where the budget is smallest.
    That is precisely what ``min_center_fraction`` declares, so it, not
    ``center_fraction``, is the right quantity for the core.

    Using ``center_fraction`` instead is what produced the disc collapse in
    #1069: a nominal 8% core against a 1/16 = 6.25% budget IS the entire
    mask, so the top rungs realised a pure low-pass filter with no
    incoherent aliasing at all.

    Returns ``center_fraction`` unchanged when no floor was declared, so an
    arm that does not ask for one keeps its masks byte-identical.
    """
    floor = self.min_center_fraction
    if floor is None:
        return center_fraction
    return max(0.0, min(float(floor), center_fraction))


def _validate_center_floor(self, max_acceleration: float) -> None:
    """Refuse an explicit ACS floor the tightest budget cannot honour.

    An EXPLICIT floor wider than ``1 / max_acceleration`` is a config error: no
    mask can deliver it, so fail at BUILD rather than silently at the top of the
    ladder (non-negotiable #3). Only when explicitly declared -- the implicit
    default mirrors ``center_fraction``, and rejecting that would refuse the
    library default at every ``max_acceleration`` above ~30.

    Called once, from ``KSpaceAccelerator.__init__``, because the guard is a
    property of the DECLARATION, not of any one family's geometry: every family
    answers the same declaration the same way. Callers must forward an undeclared
    floor as ``None`` (``build_accelerator_kwargs`` does); substituting
    ``center_fraction`` turns it into a declared one.
    """
    if self.min_center_fraction is None:
        return
    min_budget_fraction = 1.0 / max(1.0, float(max_acceleration))
    if self.min_center_fraction > min_budget_fraction:
        msg = (
            f"min_center_fraction ({self.min_center_fraction:.4f}) exceeds the "
            f"sampling budget at max_acceleration={max_acceleration:g} "
            f"({min_budget_fraction:.4f} of k-space). The ACS floor alone would "
            "consume more than the whole budget, so the declared floor is "
            "unreachable. Lower min_center_fraction or lower max_acceleration."
        )
        raise ValueError(msg)


def smallest_rung_budget(accelerator, total: int, floor: float = 0.0) -> int:
    """The fewest bins (or lines) of ``total`` any rung keeps, at least 1 and at least ``floor`` of ``total``."""
    return min(
        max(1, round(total * max(accelerator._target_sampling_fraction(t), floor)))
        for t in range(accelerator.num_timesteps)
    )


def centre_out_prefix(
    candidates: torch.Tensor, radius: torch.Tensor, keep: int, size: int
) -> torch.Tensor:
    """``[size]`` bool: the ``keep`` candidate indices nearest the centre (ties by lower index)."""
    ordered = candidates[argsort(radius[candidates])]
    kept = torch.zeros(size, dtype=torch.bool)
    kept[ordered[:keep]] = True
    return kept
