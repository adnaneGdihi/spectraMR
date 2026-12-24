"""The badge audit hook at its own module (split out of ``validation_badge``)."""

from __future__ import annotations

from spectramr.infrastructure.reporting.validation_badge import ValidationBadge
from spectramr.infrastructure.reporting.validation_badge_audit import (
    validation_badge_gates_complete,
)


def test_a_badge_without_gates_is_not_eligible_and_names_the_missing_ones():
    badge = ValidationBadge.from_gates({})
    result = validation_badge_gates_complete(badge)
    assert result.passed is False
    assert result.missing_gates == badge.missing_gates
    assert result.message.startswith("Validation badge NOT eligible")
