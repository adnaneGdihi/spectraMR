"""M4Raw NEX target arithmetic: repetitions registered onto the input frame and combined per
target mode (complex mean, phase-aligned mean, or one other repetition under ``rep_pair``)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.data.nex_averaging import reduce_reps


def _average_reps(
    reps: list[torch.Tensor],
    mode: str,
    exclude_index: int | None = None,
    shifts: Sequence[tuple[float, float]] | None = None,
    pair_position: int = 0,
) -> torch.Tensor:
    """Combine complex k-space repetitions per :data:`VALID_TARGET_MODES`.

    Args:
        reps: The per-repetition complex k-space tensors.
        mode: One of :data:`VALID_TARGET_MODES`.
        exclude_index: When set (leave-one-out NEX target), that repetition is
            dropped from the average. The intended use is to exclude the rep
            used as the *input*, so the target's noise is statistically
            independent of the input's — otherwise input and target share the
            input rep's noise at amplitude ``1/N`` and the supervision is biased
            toward preserving that noise. ``None`` (default) averages all reps
            (byte-identical to the legacy behaviour).
        shifts: When set, the ``(dy, dx)`` displacement in pixels of each of
            ``reps`` in one common frame (:mod:`m4raw_registration`, #2849). Every
            repetition is translated onto the anchor before its phase is aligned,
            so subject motion between repetitions does not superpose shifted
            images. ``None`` averages them as acquired.
        pair_position: ``rep_pair`` only: which of the repetitions other than
            ``exclude_index`` (in order) is the target. 0 is the first other one.

    Phase alignment is anchored to the excluded repetition when there is one,
    else to ``reps[0]``: in both cases the input's frame. Anchoring to the first
    *retained* repetition left the leave-one-out target at that repetition's
    receiver phase (median 113 deg from the input on M4Raw, #1863), which a
    phase-equivariant network cannot produce. The anchor contributes its frame,
    not its noise, which is also how ``rep_pair`` aligns.
    """
    return reduce_reps(reps, mode, exclude_index, shifts, pair_position)


def _in_input_frame(
    reps: list[torch.Tensor], k: int, j: int, shifts: Sequence[tuple[float, float]] | None
) -> torch.Tensor:
    """Repetition ``j`` registered (when ``shifts`` are given) and phase-aligned onto ``reps[k]``."""
    pair_shifts = None if shifts is None else [shifts[k], shifts[j]]
    return reduce_reps([reps[k], reps[j]], "rep_pair", 0, pair_shifts, 0)
