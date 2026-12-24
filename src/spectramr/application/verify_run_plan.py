"""The ``PLAN.bend`` rows of ``spectramr verify-run``: one row per declared intent, proven by Bend.

Each intent the arm's plan states is a row: ``pass`` when the kernel proves it, ``fail``
when the kernel refutes it, ``unverified`` when it cannot be stated or decided. The
arm's verdict follows Article 5: ``failed`` on any fail row, else ``partial`` on any
unverified row, else ``proven``. A missing ``bend`` leaves every theorem unverified
with the reason ``bend not installed`` (``bend_absent``), which is reported, not an
error. A timeout or output that is neither a proof nor a refutation sets
``prover_error``, which ``verify_run`` turns into exit 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.application.verify_run_checks import Row, Status

__all__ = ["PLAN_CHECK", "PlanCheck", "plan_check"]

PLAN_CHECK = "plan"
_SOURCE = "PLAN.bend"


@dataclass(frozen=True)
class PlanCheck:
    rows: list[Row]
    text: str | None = None
    prover_error: str | None = None
    bend_absent: bool = False

    @property
    def unverified(self) -> tuple[str, ...]:
        """Every intent whose row is unverified, so the report field cannot disagree with the rows."""
        return tuple(r.subject for r in self.rows if r.status is Status.UNVERIFIED)

    @property
    def verdict(self) -> str:
        """``failed``, ``partial`` or ``proven`` over every applicable intent's row."""
        from spectramr.infrastructure.validation.plan_facts.plan_bend import plan_status

        failed = any(r.status is Status.FAIL for r in self.rows)
        return plan_status(failed, bool(self.unverified or self.prover_error))

    @property
    def notice(self) -> str | None:
        """The loud line a ``partial`` plan prints; ``None`` for ``proven`` or ``failed``."""
        if self.verdict != "partial":
            return None
        why = "bend not installed; " if self.bend_absent else ""
        return f"PLAN.bend PARTIAL: {why}unverified intents: {', '.join(self.unverified)}"


def _row(intent: str, status: Status, observed: str | None, reason: str | None) -> Row:
    return Row(PLAN_CHECK, intent, "holds", observed, status, _SOURCE, reason)


def plan_check(arm: Any, why_absent: str | None = None) -> PlanCheck:
    """The plan rows for one arm's ``ArmFacts``; every intent unverified when there are none."""
    from spectramr.infrastructure.validation.plan_facts import plan_bend
    from spectramr.infrastructure.validation.plan_facts.plan_parts import (
        PLAN_PARTS,
        render_parts,
    )

    if arm is None:
        why = f"no ArmFacts to render the plan from ({why_absent})"
        return PlanCheck([_row(n, Status.UNVERIFIED, None, why) for n in PLAN_PARTS])
    text, _ = plan_bend.render_plan(arm)
    intents = [part.name for part, _ in render_parts(arm)]
    try:
        verdict = plan_bend.check_plan(arm)
    except Exception as exc:  # a prover that cannot run is reported on every row, never a pass
        why = f"the plan was not checked: {type(exc).__name__}: {exc}"
        rows = [_row(n, Status.UNVERIFIED, None, why) for n in intents]
        return PlanCheck(rows, text, why)
    rows = []
    for name in intents:
        if name in verdict.failed:
            rows.append(_row(name, Status.FAIL, "refuted", verdict.reasons.get(name)))
        elif name in verdict.unverified or name not in verdict.passed:
            why = verdict.reasons.get(name, "the kernel reported no outcome for this intent")
            rows.append(_row(name, Status.UNVERIFIED, None, why))
        else:
            rows.append(_row(name, Status.PASS, "proven", None))
    return PlanCheck(rows, text, verdict.prover_error, verdict.bend_absent)
