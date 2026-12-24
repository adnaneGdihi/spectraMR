"""Messages for an early-stopping monitor that cannot be resolved."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.services.metric_keys import early_stop_monitor_candidates
from spectramr.pipelines.validation_evidence import VALIDATION_FAILURE_SENTINEL


def _monitor_not_applicable_reason(strategy: Any, monitor_key: str) -> str:
    """Explain a persistently non-finite monitor, when the computer declared why.

    ``ValidationMetricsComputer`` records a machine-readable
    :class:`NotApplicableReason` for metrics it excluded (an unresolvable
    ``data_range``, a missing ROI mask), which a bare NaN cannot express. Recover
    it so the raise says *why* there is no number instead of only that there
    isn't one.

    Defensive by design, and safe to be: this decorates an exception message that
    is raised either way. A failed lookup degrades the explanation, never the
    decision -- which is the only shape in which a ``getattr`` chain over a
    strategy is acceptable here.
    """
    computer = getattr(strategy, "_validation_computer", None)
    reasons = getattr(computer, "last_not_applicable", None) or {}
    # The monitor is `val_<metric>`; the computer keys on the bare metric name.
    for name, reason in reasons.items():
        if monitor_key in (name, f"val_{name}"):
            return f"declared not-applicable ({reason}) by the metrics computer."
    if reasons:
        return f"the metrics computer declared these not-applicable this event: {sorted(reasons)}."
    return (
        "no not-applicable reason was recorded, so the NaN came from the metric "
        "itself (a diverged model, or an all-NaN forward pass)."
    )


#: A bare failure sentinel, NOT a metric vocabulary; owned by ``validation_evidence``.
#: Any consumer that reads it as "the metrics this arm produces" misattributes an
#: upstream crash to the arm's configuration.
_VALIDATION_FAILURE_SENTINEL = VALIDATION_FAILURE_SENTINEL


def _unresolvable_monitor_error(monitor: str, val_metrics: dict[str, Any], iteration: int) -> str:
    """Explain an unresolvable early-stopping monitor, blaming the right thing.

    Fatal in both branches, for the #178 reason at the call site: an unresolvable
    monitor costs early stopping AND the best checkpoint at once, while the run
    exits 0 reporting success. Only the ATTRIBUTION is decided here.

    The distinction matters because the two causes have opposite remedies. A
    genuinely absent key is a YAML defect and the user must edit
    ``early_stopping.metric``. A ``val_metrics`` that holds *only*
    :data:`_VALIDATION_FAILURE_SENTINEL` means validation itself failed and
    returned its sentinel -- the monitor is absent as a CONSEQUENCE. The Aug-2026
    run that exposed this died with ``available: ['validation_error']`` and was
    told to fix a metric that was entirely correct: ``val_hfen_mean`` is
    synthesized by averaging the per-level ``val_hfen_{accel}x`` entries,
    ``hfen`` was in ``metrics.compute``, and the resolver already tries the
    ``val_``-prefixed spelling, the bare one and every cascading suffix. No edit
    to that YAML could have helped, and the message sent the user looking anyway.
    """
    if set(val_metrics) == {_VALIDATION_FAILURE_SENTINEL}:
        return (
            f"Validation FAILED at iteration {iteration}: it produced no metrics "
            f"at all, only the failure sentinel "
            f"{{'{_VALIDATION_FAILURE_SENTINEL}': ...}}.\n"
            f"  early_stopping.metric: '{monitor}' -- this is NOT the problem; "
            "do not change it.\n"
            "The upstream failure is logged before this line -- search the run "
            "log for '[Cascading Validation]', the strategy's only remaining "
            "producer of the sentinel. If the log is missing, "
            "provenance.json records where it went under `logging`.\n"
            "Fatal rather than skipped because early stopping and "
            "best-checkpoint selection both depend on a metric that will never "
            "arrive: every later validation event runs the same code on the same "
            "shapes, so continuing would train to max_iterations and write no "
            "best checkpoint while still reporting success."
        )
    return (
        f"Early-stopping monitor '{monitor}' is not among the validation metrics "
        f"this arm produces.\n"
        f"  tried:     {early_stop_monitor_candidates(monitor)}\n"
        f"  available: {sorted(val_metrics)}\n"
        "Early stopping AND best-checkpoint selection both depend on this key, "
        "so continuing would train to max_iterations and write no best "
        "checkpoint, while still reporting success. Fix `early_stopping.metric` "
        "to name a metric the arm computes, or disable early stopping."
    )
