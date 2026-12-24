"""Planted violations for ``twin_degradation_knobs_known``, one per degradation field."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.validation.witness.checks import twin_knob_checks as tkc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _subject(physics: Any) -> WitnessSubject:
    return WitnessSubject.for_audit(None, SimpleNamespace(physics=physics))


def _twin(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(digital_twin=DigitalTwinConfig(**kw))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("progressive_degradations", ["b_0"]),
        ("degradation_ranges", {"b_0": (0.0, 1.0)}),
        ("degradation_schedules", {"b_0": "linear"}),
        ("severity_axes", {"b_0": {"start": 0.0, "end": 1.0}}),
    ],
)
def test_b_0_in_any_field_is_an_error(field: str, value: Any) -> None:
    verdict = tkc.twin_degradation_knobs_known(
        _subject(_twin(**({"progressive_degradations": []} | {field: value})))
    )
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert "b_0" in verdict.message
    assert f"physics.digital_twin.{field}" in verdict.yaml_keys


def test_a_disabled_twin_is_still_checked() -> None:
    verdict = tkc.twin_degradation_knobs_known(
        _subject(_twin(enabled=False, progressive_degradations=["b_0"]))
    )
    assert verdict.passed is False


def test_a_valid_twin_config_passes() -> None:
    verdict = tkc.twin_degradation_knobs_known(
        _subject(
            _twin(
                enabled=True,
                progressive_degradations=["motion", "noise", "cartesian_undersamp"],
                degradation_schedules={"motion": "step"},
                severity_axes={"cartesian_undersamp": {"start": 2, "end": 16}},
            )
        )
    )
    assert verdict.passed is True and verdict.severity is Severity.INFO


def test_no_physics_block_passes() -> None:
    assert tkc.twin_degradation_knobs_known(_subject(None)).passed is True


def test_registered_from_a_cold_import_of_the_witness_package() -> None:
    """Registered is not reachable: a same-process test may have imported the module itself."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectramr.infrastructure.validation.witness as w;"
            "x = w.get_witness_registry().get('twin_degradation_knobs_known');"
            "print(str(x.stage), [str(t) for t in x.tiers], str(x.severity))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "declare ['1'] error"
