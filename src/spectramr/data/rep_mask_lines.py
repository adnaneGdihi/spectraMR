"""One-dimensional repetition masks: ``(M1, M2)`` over a slice's phase-encode columns."""

from __future__ import annotations

import torch

from spectramr.data.normalization.kspace_scale import acs_band_rows
from spectramr.data.rep_mask_patterns import seeded_generator as _generator

__all__ = ["VALID_MODES", "draw_rep_masks"]

VALID_MODES: frozenset[str] = frozenset({"independent", "complementary", "same", "full_target"})


def _acs(width: int, center_fraction: float) -> torch.Tensor:
    """Centred calibration lines, on ``fft2c``'s centred k-space convention."""
    acs = torch.zeros(width, dtype=torch.bool)
    acs[acs_band_rows(width, center_fraction, min_lines=0)] = True
    return acs


def _draw(
    support: torch.Tensor, acs: torch.Tensor, acceleration: float, gen: torch.Generator
) -> torch.Tensor:
    """ACS plus a uniform draw of the remaining lines, ``|mask| = |support| / R``.

    Raises:
        ValueError: when the ACS alone fills the budget; the mask would be the
            ACS at a lower R than declared.
    """
    mask = acs.clone()
    candidates = torch.nonzero(support & ~acs).flatten()
    extra = round(int(support.sum()) / acceleration) - int(acs.sum())
    if extra <= 0:
        raise ValueError(
            f"complementary_rep_masking: the {int(acs.sum())} ACS lines fill the "
            f"{int(acs.sum()) + extra}-line budget of R={acceleration:g} on "
            f"{int(support.sum())} supported lines, so the mask would be the ACS alone at "
            f"R={int(support.sum()) / max(1, int(acs.sum())):.3g}. Lower center_fraction."
        )
    chosen = candidates[torch.randperm(candidates.numel(), generator=gen)[:extra]]
    mask[chosen] = True
    return mask


def _m2_independent(support, acs, m1, acceleration, keys) -> torch.Tensor:
    return _draw(support, acs, acceleration, _generator(*keys, "m2"))


def _m2_same(support, acs, m1, acceleration, keys) -> torch.Tensor:
    return m1.clone()


def _m2_full_target(support, acs, m1, acceleration, keys) -> torch.Tensor:
    return support.clone()


def _m2_complementary(support, acs, m1, acceleration, keys) -> torch.Tensor:
    rest = torch.nonzero(support & ~m1).flatten()
    if acceleration > 2:
        budget = int((m1 & ~acs).sum())
        rest = rest[torch.randperm(rest.numel(), generator=_generator(*keys, "m2"))[:budget]]
    m2 = acs.clone()
    m2[rest] = True
    return m2


#: How the second repetition's mask is drawn, by ``mode``. Same set as ``VALID_MODES``.
_M2_BY_MODE = {
    "independent": _m2_independent,
    "same": _m2_same,
    "full_target": _m2_full_target,
    "complementary": _m2_complementary,
}


def draw_rep_masks(
    support: torch.Tensor,
    *,
    acceleration: float,
    center_fraction: float,
    mode: str,
    keys: tuple[object, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(M1, M2)`` over one slice's phase-encode columns.

    Args:
        support: ``(W,)`` bool, the columns the acquisition covers.
        acceleration: ``R >= 1``, as a fraction of the support.
        center_fraction: ACS width as a fraction of ``W``; always in both masks.
        mode: one of :data:`VALID_MODES`.
        keys: seed material; ``M1`` is a function of these alone.

    Returns:
        ``M1`` within the support, and ``M2`` with the structural zeros
        (``~support``) added, both ``(W,)`` bool.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid: {sorted(VALID_MODES)}.")
    acs = _acs(support.numel(), center_fraction) & support
    m1 = _draw(support, acs, acceleration, _generator(*keys, "m1"))
    m2 = _M2_BY_MODE[mode](support, acs, m1, acceleration, keys)
    return m1, m2 | ~support
