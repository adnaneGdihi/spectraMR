"""The Tier-1 audit hook over a validation badge.

Split out of :mod:`spectramr.infrastructure.reporting.validation_badge`, which keeps the
badge and its gate records.
"""

from __future__ import annotations

from dataclasses import dataclass

from spectramr.infrastructure.reporting.validation_badge import ValidationBadge

__all__ = ["BadgeAuditResult", "validation_badge_gates_complete"]


@dataclass(frozen=True)
class BadgeAuditResult:
    """Outcome of the ``validation_badge_gates_complete`` audit hook.

    Attributes:
        passed: ``True`` iff the badge is clinical-pilot-eligible.
        missing_gates: Required gates absent from the badge.
        failed_gates: Required gates present but with ``passed = False``.
        message: Single human-readable summary line.
    """

    passed: bool
    missing_gates: tuple[str, ...]
    failed_gates: tuple[str, ...]
    message: str


def validation_badge_gates_complete(badge: ValidationBadge) -> BadgeAuditResult:
    """Tier-1 audit hook — refuses clinical-pilot eligibility without all gates green.

    Implements the audit-hook contract from
    ``TODO/backlog_ulf_radiologist_acceptance_roadmap.md`` ULF-PR-26.
    A run cannot be marked "clinical-pilot-eligible" if any required
    gate is missing or failing — silent fallbacks at this gate would
    leak unsafe models into pilot deployment (CLAUDE.md pitfall #9).

    Args:
        badge: A :class:`ValidationBadge` produced by the nightly
            validation pipeline.

    Returns:
        :class:`BadgeAuditResult` with ``passed = badge.eligible`` plus
        diagnostic detail (which gates are missing or failing). The
        regulatory CLI (ULF-PR-27) consults this to decide whether to
        emit the bundle.
    """
    if badge.eligible:
        return BadgeAuditResult(
            passed=True,
            missing_gates=(),
            failed_gates=(),
            message=(
                f"All {len(badge.required_gates)} required gates passed — clinical-pilot eligible."
            ),
        )
    parts: list[str] = []
    if badge.missing_gates:
        parts.append(f"missing: {list(badge.missing_gates)}")
    if badge.failed_gates:
        parts.append(f"failed: {list(badge.failed_gates)}")
    return BadgeAuditResult(
        passed=False,
        missing_gates=badge.missing_gates,
        failed_gates=badge.failed_gates,
        message="Validation badge NOT eligible — " + "; ".join(parts) + ".",
    )
