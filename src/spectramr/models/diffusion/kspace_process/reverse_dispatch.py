"""Which reverse loop a sampler call runs."""

from __future__ import annotations

from spectramr.models.diffusion.kspace_process.reverse_additive import sample_additive
from spectramr.models.diffusion.kspace_process.reverse_replace_freeze import sample_replace_freeze
from spectramr.models.diffusion.kspace_process.reverse_replace_freeze_dc import (
    sample_replace_freeze_dc,
)
from spectramr.models.diffusion.reverse_additive_normalized import sample_additive_normalized
from spectramr.models.diffusion.reverse_freeze import FREEZABLE_REVERSE_MODES, FROZEN_REVERSE_MODE
from spectramr.models.diffusion.reverse_refine import sample_reveal_refine
from spectramr.models.diffusion.reverse_single_call import sample_single_call
from spectramr.models.diffusion.reverse_support_ordered import sample_support_ordered


def reverse_loop_key(reverse_mode: str, frozen: bool) -> str:
    """The ``_REVERSE_LOOPS`` key a call runs: the frozen loop when a freezable mode froze."""
    if reverse_mode not in _REVERSE_LOOPS:
        raise ValueError(
            f"reverse_mode={reverse_mode!r} has no reverse loop. Registered: {sorted(_REVERSE_LOOPS)}."
        )
    if not frozen:
        return reverse_mode
    if reverse_mode not in FREEZABLE_REVERSE_MODES:
        raise ValueError(
            f"reverse_mode={reverse_mode!r} writes each coefficient once and cannot freeze."
        )
    return FROZEN_REVERSE_MODE


#: ``reverse_mode`` -> reverse loop. Every key of ``VALID_REVERSE_MODES`` must be
#: here; ``test_kspace_process`` pins the two sets equal.
_REVERSE_LOOPS = {
    "additive": sample_additive,
    "additive_normalized": sample_additive_normalized,
    "replace_freeze": sample_replace_freeze,
    "replace_freeze_dc": sample_replace_freeze_dc,
    "replace_freeze_dc_t0": sample_replace_freeze_dc,
    "reveal_refine_dc": sample_reveal_refine,
    "single_call_dc": sample_single_call,
    "support_ordered_dc": sample_support_ordered,
}
