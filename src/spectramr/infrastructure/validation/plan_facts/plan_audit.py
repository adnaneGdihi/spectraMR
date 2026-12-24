"""The audit's ``PLAN.bend`` verdicts: each declared intent, proven by the Bend kernel.

One verdict per intent, named ``plan.<intent>``. A refuted intent is an ERROR. An intent
that is unverified by design (the arm declares nothing for the intent to honour) is INFO:
a default is not a declaration, and grading it as a warning would fail the arm under
``--strict`` for a choice it never made. An intent whose facts could not be read, a plan
the kernel could not decide and a ``bend`` that is missing or not Bend 2 are ERRORS: the
plan replaces checks, so an undecided plan must not read as a pass.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Tier,
    WitnessVerdict,
)

__all__ = ["PLAN_PREFIX", "plan_verdicts"]

PLAN_PREFIX = "plan."
_CATEGORY = "plan_bend"
_UNDECIDED = "plan.undecided"
_REFUTED_HINT = (
    "The declaration and the code that runs disagree; the message names the intent. "
    "Fix the YAML key the intent reads, or run `spectramr verify-run` for the PLAN.bend text."
)
_UNDECIDED_HINT = (
    "Install bend 2 (~/.bend/bin/bend) on this host, or fix the model file the message "
    "names: an undecided plan is not a pass."
)


def _verdict(
    name: str, passed: bool, message: str, severity: Severity, hint: str | None = None
) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=name,
        passed=passed,
        message=message,
        severity=severity,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        fix_hint=hint,
    )


def _undecided(message: str) -> list[WitnessVerdict]:
    return [_verdict(_UNDECIDED, False, message, Severity.ERROR, _UNDECIDED_HINT)]


def plan_verdicts(settings: Any) -> list[WitnessVerdict]:
    """The verdicts of the arm's ``PLAN.bend``, in the plan's intent order."""
    from spectramr.infrastructure.validation.plan_facts import extract_facts
    from spectramr.infrastructure.validation.plan_facts.plan_bend import (
        BEND_ABSENT,
        WrongBendError,
        check_plan,
    )

    try:
        facts = extract_facts(settings)
    except Exception as exc:  # the audit reports it; a plan with no facts proves nothing
        return _undecided(f"PLAN.bend facts could not be read: {type(exc).__name__}: {exc}")
    try:
        verdict = check_plan(facts)
    except WrongBendError as exc:
        return _undecided(f"PLAN.bend was not checked: {exc}")
    if verdict.bend_absent:
        return _undecided(f"PLAN.bend was not checked: {BEND_ABSENT}")
    out: list[WitnessVerdict] = []
    if verdict.prover_error:
        out += _undecided(f"PLAN.bend was not decided: {verdict.prover_error}")
    for name in verdict.failed:
        why = verdict.reasons.get(name) or "the kernel refuted it"
        message = f"refuted: {why}"
        out.append(_verdict(PLAN_PREFIX + name, False, message, Severity.ERROR, _REFUTED_HINT))
    for name in verdict.passed:
        out.append(_verdict(PLAN_PREFIX + name, True, "proven", Severity.INFO))
    for name in verdict.unverified:
        if name in verdict.failed:
            continue
        why = verdict.reasons.get(name, "not decided")
        if name in verdict.unread:
            message = f"unverified, the run raises on it: {why}"
            out.append(_verdict(PLAN_PREFIX + name, False, message, Severity.ERROR, _REFUTED_HINT))
            continue
        out.append(_verdict(PLAN_PREFIX + name, False, f"unverified: {why}", Severity.INFO))
    return out
