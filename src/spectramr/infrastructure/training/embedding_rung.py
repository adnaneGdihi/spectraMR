"""Which cascade rung a validation step's embedding row comes from.

A cascading validation (``DiffusionTrainingStrategy``) scores one reconstruction per
acceleration of ``validation.cascade.levels`` and then any held-out accelerations. The
capture keeps exactly one of them: ``logging.diagnostics.embeddings.cascade_rung`` when
declared (it must be on the in-distribution ladder), otherwise the ladder level nearest
``undersampling.base_acceleration`` (the acceleration the loader applies) in log ratio,
ties to the lower. Held-out points are never on the ladder, and a later block at the
pinned acceleration never replaces the first one, so they cannot win.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr.core.cascade_levels import resolve_cascade_levels

__all__ = ["SEMANTICS", "pinned_rung"]

#: Stamped into ``status.json``: what one row stands for beyond the pooling itself.
SEMANTICS = {
    "rows": "rank 0's share of the validation set only (no gather under DDP)",
    "ensemble_reduction": "last_member (the score uses the member mean)",
    "recorrupted_inference": "last draw (the score uses the draw mean)",
    "chunked_call": "each chunk's last bottleneck call, in loader order",
}


def pinned_rung(
    config: Any, declared: float | None, knob: str = "logging.diagnostics.embeddings.cascade_rung"
) -> tuple[float | None, str]:
    """``(acceleration, rule)`` of the rung the capture keeps on a cascading validation.

    ``knob`` names the declaring key in the messages; the line saliency resolves its rung here.
    """
    ladder = [float(a) for a in resolve_cascade_levels(getattr(config, "validation", None))]
    if declared is not None:
        if float(declared) not in ladder:
            raise ValueError(
                f"{knob}={declared} is not on the "
                f"in-distribution validation ladder {ladder} (validation.cascade.levels)."
            )
        return float(declared), f"declared: {knob}"
    undersampling = getattr(config, "undersampling", None)
    base = getattr(undersampling, "base_acceleration", None)
    if base is None:
        return None, "no undersampling.base_acceleration: a cascading validation disables"
    base = float(base)
    rung = min(ladder, key=lambda a: (abs(math.log(a / base)), a))
    return rung, (
        f"validation.cascade level nearest undersampling.base_acceleration={base:g} "
        "(log ratio, ties to the lower)"
    )
