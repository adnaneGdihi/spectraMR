"""Planted violations for ``degradation_policy_ranges_are_physical``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.severity_axes import SeverityAxis
from spectramr.infrastructure.validation.witness import get_witness_registry
from spectramr.infrastructure.validation.witness.checks.degradation_policy_checks import (
    degradation_policy_ranges_are_physical,
)
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _verdict(owner: str, **ranges):
    axes = {k: SeverityAxis(start=a, end=b) for k, (a, b) in ranges.items()}
    block = SimpleNamespace(severity_axes=axes)
    qm = SimpleNamespace(picker=block) if owner == "picker" else None
    policy = block if owner == "policy" else None
    training = SimpleNamespace(degradation_policy=policy, quality_matching=qm)
    return degradation_policy_ranges_are_physical(
        WitnessSubject.for_audit(None, SimpleNamespace(training=training))
    )


@pytest.mark.parametrize("owner", ["policy", "picker"])
@pytest.mark.parametrize(
    ("axis", "ends", "reason"),
    [
        ("rigid_motion", (-1.0, 4.0), "outside the valid range"),
        ("rigid_motion", (4.0, 0.0), "against the declared"),
        ("warp_drive", (0.0, 1.0), "unknown degradation"),
    ],
)
def test_each_violation_is_an_error(owner, axis, ends, reason) -> None:
    verdict = _verdict(owner, **{axis: ends})
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert reason in verdict.message and axis in verdict.message


def test_a_physical_range_and_no_range_pass() -> None:
    assert _verdict("policy", gradient_delay=(0.0, 0.8), rigid_motion=(0.0, 4.0)).passed
    assert _verdict("policy").passed
    names = {w.name for w in get_witness_registry().all()}
    assert "degradation_policy_ranges_are_physical" in names
