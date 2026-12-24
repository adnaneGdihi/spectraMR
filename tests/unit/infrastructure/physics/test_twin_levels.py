"""Planted violations for ``validate_degradation_knobs``, one per field and rule shape."""

from __future__ import annotations

from typing import Any

import pytest

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.twin_levels import validate_degradation_knobs


def _knobs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "progressive_degradations": ["motion", "noise", "b0", "b1", "cartesian_undersamp"],
        "degradation_ranges": {"motion": (0.0, 1.0), "noise": (0.1, 0.9)},
        "degradation_schedules": {"motion": "step"},
        "severity_axes": {"cartesian_undersamp": {"start": 2, "end": 16, "schedule": "log"}},
    }
    return base | overrides


def test_a_valid_twin_config_passes() -> None:
    validate_degradation_knobs(**_knobs())
    twin = DigitalTwinConfig(**_knobs())
    validate_degradation_knobs(
        progressive_degradations=twin.progressive_degradations,
        degradation_ranges=twin.degradation_ranges,
        degradation_schedules=twin.degradation_schedules,
        severity_axes=twin.severity_axes,
    )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("progressive_degradations", ["b_0"], "Unknown progressive_degradations entries"),
        ("degradation_ranges", {"b_0": (0.0, 1.0)}, "Unknown degradation_ranges keys"),
        ("degradation_schedules", {"b_0": "linear"}, "Unknown degradation_schedules keys"),
        ("severity_axes", {"b_0": {"start": 0.0, "end": 1.0}}, "not in DEGRADATION_REGISTRY"),
    ],
)
def test_an_unknown_axis_is_refused_in_every_field(field: str, value: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_degradation_knobs(**_knobs(**{field: value}))


def test_a_native_severity_axis_is_refused() -> None:
    with pytest.raises(ValueError, match="names a native twin axis"):
        validate_degradation_knobs(**_knobs(severity_axes={"gibbs": {"start": 0, "end": 1}}))


def test_an_unapplied_severity_axis_is_refused() -> None:
    with pytest.raises(ValueError, match="is never applied"):
        validate_degradation_knobs(**_knobs(progressive_degradations=["motion"]))


@pytest.mark.parametrize("bad", [(0.5, 0.2), (-0.1, 1.0), (0.0, 1.5)])
def test_a_range_outside_the_unit_interval_is_refused(bad: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="0 <= vmin <= vmax <= 1"):
        validate_degradation_knobs(**_knobs(degradation_ranges={"motion": bad}))


def test_a_severity_axis_also_keyed_in_ranges_is_refused() -> None:
    ranges = {"cartesian_undersamp": (0.0, 1.0)}
    with pytest.raises(ValueError, match="one owner per axis"):
        validate_degradation_knobs(**_knobs(degradation_ranges=ranges))
