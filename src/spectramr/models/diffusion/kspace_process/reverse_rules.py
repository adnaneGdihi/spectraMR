"""Per-step rules the reverse loops share."""

from __future__ import annotations

from spectramr.models.diffusion.kspace_process.modes import TERMINAL_OVERWRITE_REVERSE_MODES


def terminal_overwrite(reverse_mode: str, frozen: bool, last: bool) -> bool:
    """Whether this call is the t0 mode's terminal rewrite of the unobserved bins."""
    return reverse_mode in TERMINAL_OVERWRITE_REVERSE_MODES and not frozen and last


def step_is_inert(dc_method: str, reverse_dc: str, reveals: bool, overwrite: bool) -> bool:
    """A step that reveals nothing under per-step hard DC leaves the state bit-identical,
    unless it is the terminal overwrite; only then may the loop skip its model call."""
    return dc_method == "hard" and reverse_dc == "per_step" and not reveals and not overwrite
