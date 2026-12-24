"""The offline NEX average of an M4Raw split and the one reduction of a repetition group.

Both are ``spectramr_io.nex``'s: the shifts of every repetition against the first are estimated
on the central window, each later repetition is translated onto the first, then every repetition
is phase-aligned onto the first and averaged. ``average_split`` writes
``<subject>_<contrast>00.h5`` per group with the ``nex_*`` attributes the triplet loader reads.
The tensor's device picks the backend; ``device`` has no default.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.core.native_extension import extension_for, extension_submodule

__all__ = [
    "AVERAGE_MODE",
    "AVERAGE_REGISTRATION",
    "average_group",
    "average_reps",
    "average_split",
    "group_split",
    "reduce_reps",
]

_SYMBOLS = (
    "nex_average_cpu",
    "gpu_nex_average",
    "gpu_nex_workspace",
    "nex_estimator",
    "m4raw_group_split",
    "m4raw_parse_file_id",
    "read_hdf5",
    "hdf5_members",
    "rewrite_h5",
)


extension_for("the NEX averaging (spectramr_io.nex)", _SYMBOLS)
_module = extension_submodule("the NEX averaging (spectramr_io.nex)", "nex")
AVERAGE_MODE = _module.AVERAGE_MODE
AVERAGE_REGISTRATION = _module.AVERAGE_REGISTRATION
average_group = _module.average_group
average_reps = _module.average_reps
average_split = _module.average_split
group_split = _module.group_split


def reduce_reps(
    reps: Sequence[torch.Tensor],
    mode: str,
    exclude_index: int | None = None,
    shifts: Sequence[tuple[float, float]] | None = None,
    pair_position: int = 0,
) -> torch.Tensor:
    """``average_reps`` of ``(S, C, H, W)`` or ``(C, H, W)`` repetitions, the result in the input's rank.

    The wheel refuses an unknown mode, a missing or out-of-range ``exclude_index``, a ``rep_pair``
    without a pair, and shifts of the wrong length; the shifts, when given, replace the estimate.
    """
    three_d = bool(reps) and reps[0].dim() == 3
    stacked = [r.unsqueeze(0) for r in reps] if three_d else list(reps)
    result = average_reps(
        stacked,
        registration=None if shifts is not None else "none",
        shifts=shifts,
        exclude_index=exclude_index,
        mode=mode,
        pair_position=pair_position,
        threads=None,
    ).kspace
    result = result if torch.is_tensor(result) else torch.from_numpy(result)
    return result[0] if three_d else result
