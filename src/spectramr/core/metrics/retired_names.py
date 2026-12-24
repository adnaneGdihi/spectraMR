"""Metric names the k-space filling cohort may no longer declare: one table.

``kspace_error`` scores whatever complex image the scoring transform hands it: the
SENSE-combined image under ``ifft_sense_adjoint`` and every coil under
``ifft_magnitude`` or scoring domain ``kspace``. The cohort reports both kinds of arm
side by side, so it declares ``kspace_error_combined`` or ``kspace_error_per_coil``
instead, and is refused the shared name. Every other arm keeps ``kspace_error``
unchanged (owner decision on #4090, 2026-11-22); retiring it corpus-wide is a
follow-up.

Cohort membership is ``infrastructure.validation.cohort_scope.is_kspace_filling_cohort``
(declared facts, never the file path); ``core`` cannot import it, so the gate is applied
by ``validation_metric_set.cohort_metric_refusal``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

__all__ = ["COHORT_RETIRED_METRICS", "retired_metric_message", "retired_metric_refusal"]

#: Lower-cased name the cohort may not declare -> what to declare instead.
COHORT_RETIRED_METRICS: dict[str, str] = dict.fromkeys(
    ("kspace_error", "kspaceerror"),
    "kspace_error scores whichever image the transform hands it; declare "
    "kspace_error_combined (the spectrum of the coil-combined complex image; "
    "validation.scoring.output_transform: ifft_sense_adjoint, sense_magnitude, "
    "sense_weighted_magnitude or magnitude) or kspace_error_per_coil (every coil's spectrum; ifft_magnitude, or "
    "scoring domain kspace on multi-coil data)",
)


def retired_metric_message(name: str) -> str | None:
    """The replacement text for a cohort-retired ``name``, or ``None``."""
    return COHORT_RETIRED_METRICS.get(str(name).lower())


def _declared(config: Any) -> Iterable[tuple[str, str]]:
    metrics = getattr(config, "metrics", None)
    for name in getattr(metrics, "compute", None) or ():
        yield "metrics.compute", str(name)
    if not getattr(metrics, "compute", None) and getattr(metrics, "compute_kspace_error", False):
        yield "metrics.compute_kspace_error", "kspace_error"
    scoring = getattr(getattr(config, "validation", None), "scoring", None)
    declared = getattr(scoring, "compute", None) or ()
    names = [k for k, on in declared.items() if on] if isinstance(declared, dict) else declared
    for name in names:
        yield "validation.scoring.compute", str(name)


def retired_metric_refusal(config: Any) -> str | None:
    """Why ``config``'s declared metrics name a cohort-retired metric, or ``None``.

    Not gated: the caller decides the arm is in the cohort (``cohort_metric_refusal``).
    """
    hits = [
        f"{where} names {name!r}: {msg}"
        for where, name in _declared(config)
        if (msg := retired_metric_message(name)) is not None
    ]
    if not hits:
        return None
    return "The k-space filling cohort may not declare kspace_error. " + "; ".join(hits) + "."
