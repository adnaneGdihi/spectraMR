"""Startup logs a non-passing witness at its severity: an INFO notice is not a warning."""

from __future__ import annotations

import logging

import pytest

from spectramr.bootstrap import log_witness_findings
from spectramr.infrastructure.validation.witness.registry import Severity, WitnessVerdict

pytestmark = pytest.mark.unit


def _verdict(name: str, passed: bool, severity: Severity) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=name, passed=passed, message=f"{name} says so", severity=severity
    )


def test_an_info_notice_is_logged_at_info_and_findings_at_warning(caplog) -> None:
    verdicts = [
        _verdict("historical_notice", False, Severity.INFO),
        _verdict("real_error", False, Severity.ERROR),
        _verdict("real_warning", False, Severity.WARNING),
        _verdict("all_good", True, Severity.INFO),
    ]
    with caplog.at_level(logging.INFO, logger="spectramr.bootstrap"):
        log_witness_findings(verdicts)
    levels = {r.getMessage().split(":")[0]: r.levelno for r in caplog.records}
    assert levels == {
        "[witness] historical_notice": logging.INFO,
        "[witness] real_error": logging.WARNING,
        "[witness] real_warning": logging.WARNING,
    }


def test_the_historical_calibration_notice_reaches_the_audit_but_not_the_warnings() -> None:
    """The audit renders non-passing results, so the notice stays visible there."""
    from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport
    from spectramr.infrastructure.validation.witness.checks.legacy_adapters import (
        verdict_to_health_result,
    )

    report = HealthCheckReport(
        results=[verdict_to_health_result(_verdict("historical_notice", False, Severity.INFO))]
    )
    assert report.passed and report.warnings == []
    assert [r.check_name for r in report.results if not r.passed] == ["historical_notice"]
