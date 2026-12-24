"""Cartesian k-space undersampling masks and the line-count arithmetic behind them."""

from __future__ import annotations

import math

import torch


def outer_line_count(H: int, n_center: int, R: float) -> int:
    """Outer PE lines to acquire so the TOTAL kept count realises acceleration ``R``.

    The declared acceleration is a statement about the whole acquisition:
    ``R = H / (lines actually acquired)`` — the fastMRI convention. The lines
    already spent on the fully-sampled ACS centre therefore come *out of* the
    budget, they are not free (issue #246): budgeting ``(H - n_center) / R`` outer
    lines on top of the ACS realises R = 5.3 for a declared R = 8.
    """
    n_total = max(n_center, round(H / max(R, 1e-6)))
    return max(0, n_total - n_center)


#: The ACS fraction the twin's mask always keeps (``physics.digital_twin.center_fraction``).
DEFAULT_CENTER_FRACTION = 0.08


def center_line_count(n_lines: int, center_fraction: float) -> int:
    """Lines in the always-acquired ACS band of an ``n_lines`` mask."""
    return int(n_lines * center_fraction)


def kept_line_count(acceleration: float, n_lines: int, center_fraction: float) -> int:
    """Lines :func:`simulate_undersampling` keeps at ``acceleration``: ACS plus outer lines."""
    n_center = center_line_count(n_lines, center_fraction)
    return n_center + outer_line_count(n_lines, n_center, acceleration)


def realised_acceleration(acceleration: float, n_lines: int, center_fraction: float) -> float:
    """The acceleration the mask actually realises, ``n_lines / kept lines``.

    The ACS band is a floor, so above ``max_realisable_acceleration`` every request
    realises the same ACS-only mask; ``inf`` when no line is kept.
    """
    kept = kept_line_count(acceleration, n_lines, center_fraction)
    return math.inf if kept == 0 else n_lines / kept


def max_realisable_acceleration(n_lines: int, center_fraction: float) -> float:
    """The highest acceleration ``n_lines`` lines with this ACS fraction can realise."""
    return n_lines / max(center_line_count(n_lines, center_fraction), 1)


def require_realisable_acceleration(
    acceleration: float, n_lines: int, center_fraction: float, *, rung: str
) -> None:
    """Raise when ``acceleration`` exceeds what ``n_lines`` lines with this ACS can realise.

    Above the cap the mask is the ACS band alone, so the requested rate is reported
    under its name while a lower one is measured.
    """
    cap = max_realisable_acceleration(n_lines, center_fraction)
    if acceleration > cap:
        n_center = center_line_count(n_lines, center_fraction)
        raise ValueError(
            f"{rung}={acceleration:g} is not realisable: {n_lines} lines with "
            f"center_fraction={center_fraction:g} keep {n_center} "
            f"ACS lines, so the mask caps at {cap:.2f}x and every higher rate realises the "
            f"same ACS-only mask. Declare a rate <= {cap:.2f} or lower "
            "physics.digital_twin.center_fraction."
        )


def simulate_undersampling(
    kspace: torch.Tensor,
    acceleration: float = 4.0,
    center_fraction: float = DEFAULT_CENTER_FRACTION,
    return_mask: bool = False,
    line_dim: int = -2,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Simulate Cartesian k-space undersampling.

    Retains a dense center region and randomly samples outer k-space lines.
    This causes coherent aliasing that wraps across the entire FOV,
    affecting both anatomy and markers.

    The sampling mask is drawn *randomly per call* (``torch.randperm``), so a
    caller that needs to enforce data consistency against the measurement must
    capture the exact mask used — it cannot be reconstructed afterwards. Pass
    ``return_mask=True`` to receive it.

    Args:
        kspace: Complex k-space [B, C, H, W].
        acceleration: Acceleration factor.
        center_fraction: Fraction of center lines to always acquire.
        return_mask: When True, also return the binary sampling mask
            ``[1, 1, H, 1]`` (broadcasts over B/C/W).
        line_dim: The k-space dimension whose lines are kept or dropped, -2 (rows,
            the default) or -1 (columns). The twin resolves it from
            ``physics.digital_twin.mask_axis``.

    Returns:
        Undersampled k-space ``[B, C, H, W]``, or ``(kspace, mask)`` when
        ``return_mask`` is True.
    """
    if line_dim not in (-1, -2):
        raise ValueError(f"line_dim must be -1 or -2, got {line_dim!r}")
    N = kspace.shape[line_dim]
    device = kspace.device

    center_lines = center_line_count(N, center_fraction)
    center_start = N // 2 - center_lines // 2
    center_end = center_start + center_lines

    # Outer lines come out of the R budget and are drawn from outside the centre, so the
    # realised acceleration N / (lines kept) is the declared one.
    num_outer = outer_line_count(N, center_lines, acceleration)
    outer_pool = torch.cat(
        [torch.arange(0, center_start, device=device), torch.arange(center_end, N, device=device)]
    )
    outer_indices = outer_pool[torch.randperm(outer_pool.numel(), device=device)[:num_outer]]

    line = torch.zeros(N, device=device)
    line[center_start:center_end] = 1.0
    line[outer_indices] = 1.0
    mask = line.reshape(1, 1, N, 1) if line_dim == -2 else line.reshape(1, 1, 1, N)

    undersampled = kspace * mask
    if return_mask:
        return undersampled, mask
    return undersampled
