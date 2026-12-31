"""Every pre-scan check of the patients runs, in the audit and in the run."""

import pytest

from spectramr.data.plane.datasets import _scanner_twin_patient_checks as checks


def test_every_check_is_asked_and_the_first_refusal_is_raised(monkeypatch):
    asked = []

    def refuse(config):
        raise ValueError(f"scanner_twin.{config}")

    monkeypatch.setattr(checks, "CHECKS", (asked.append, asked.append, refuse, asked.append))
    with pytest.raises(ValueError, match=r"scanner_twin\.x"):
        checks.require_patients_of("x")
    assert asked == ["x", "x"]
