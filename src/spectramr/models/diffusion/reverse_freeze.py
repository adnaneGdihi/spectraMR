"""High-acceleration freeze for the reverse loops that revisit their own estimates.

``reveal_refine_dc``, ``support_ordered_dc`` and ``replace_freeze_dc_t0`` keep an
estimated, unmeasured coefficient live after it is written: later model calls read it
back and rewrite it. A model that re-reads its own output then compounds its error.
With the stand-in ``feedback`` denoiser of
``scripts/diagnostics/reverse_hallucination_stress.py``, the unmeasured energy at R=32
reaches 2.3-3.8x the truth under these modes, against at most 1.5x under the modes that
write each coefficient once. The trained R=32 arms fabricate in the same order.

``model.model_kwargs.reverse_freeze_from_acceleration`` names the acceleration at and
above which such a mode runs ``replace_freeze_dc`` instead: each coefficient is written
once and frozen. The decision is per call, from the acceleration the schedule decodes at
its first timestep, which is the rung validation and predict start from.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from spectramr.models.diffusion.cold_rung import schedule_accelerator

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Reverse modes that rewrite a coefficient after its first write; only they can freeze.
FREEZABLE_REVERSE_MODES: frozenset[str] = frozenset(
    {"reveal_refine_dc", "replace_freeze_dc_t0", "support_ordered_dc"}
)

#: The loop a freezable mode runs at and above the threshold.
FROZEN_REVERSE_MODE = "replace_freeze_dc"

# A schedule decodes its rung to the declared factor up to float rounding.
_RELATIVE_TOLERANCE = 1e-6


class FreezeThresholdError(ValueError):
    """A refused ``reverse_freeze_from_acceleration``; ``code`` names which check fired."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def validate_freeze_from_acceleration(reverse_mode: str, value: object) -> float | None:
    """Resolve ``reverse_freeze_from_acceleration`` against ``reverse_mode``; raise on misuse.

    Raises:
        ValueError: The key is set under a mode that writes each coefficient once (it
            would be unread), or it is not a finite number above 1.
    """
    if value is None:
        return None
    if reverse_mode not in FREEZABLE_REVERSE_MODES:
        raise FreezeThresholdError(
            "unread",
            f"reverse_freeze_from_acceleration={value!r} is only read by "
            f"{sorted(FREEZABLE_REVERSE_MODES)}; reverse_sampling_mode={reverse_mode!r} "
            "already writes each coefficient once. Remove the key or change the mode."
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FreezeThresholdError(
            "not_number", f"reverse_freeze_from_acceleration must be a number, got {value!r}."
        )
    threshold = float(value)
    if not (math.isfinite(threshold) and threshold > 1.0):
        raise FreezeThresholdError(
            "out_of_range",
            f"reverse_freeze_from_acceleration must be a finite number > 1, got {value!r}."
        )
    return threshold


def require_reachable_freeze(threshold: float | None, max_acceleration: float) -> None:
    """Raise when no rung of the ladder reaches ``threshold``, which would leave the knob inert."""
    if threshold is not None and threshold > float(max_acceleration) * (1.0 + _RELATIVE_TOLERANCE):
        raise FreezeThresholdError(
            "unreachable",
            f"reverse_freeze_from_acceleration={threshold:g} is above the ladder's largest "
            f"acceleration ({float(max_acceleration):g}), so no call would ever freeze. "
            "Lower it to a declared rung or remove the key."
        )


def freezes_call(sampler: Any, timestep_schedule: Sequence[int]) -> bool:
    """Whether this reverse call starts at or above the sampler's freeze threshold."""
    threshold = getattr(sampler, "freeze_from_acceleration", None)
    if threshold is None or not timestep_schedule:
        return False
    start = int(timestep_schedule[0])
    realized = float(schedule_accelerator(sampler.process).get_acceleration_factor(start))
    return realized >= threshold * (1.0 - _RELATIVE_TOLERANCE)


__all__ = [
    "FREEZABLE_REVERSE_MODES",
    "FROZEN_REVERSE_MODE",
    "FreezeThresholdError",
    "freezes_call",
    "require_reachable_freeze",
    "validate_freeze_from_acceleration",
]
