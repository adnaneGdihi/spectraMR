"""``validation.gates.held_out_twin``: an anchored level grid and a degradation-only twin."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema
from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.validation import ValidationGatesConfigSchema

_TWIN = {"enabled": True, "marker_type": "none", "enable_motion": True}


def _schema(levels=(1.0, 1.25, 1.5, 1.75), **twin):
    return HeldOutTwinConfigSchema(levels=list(levels), twin=DigitalTwinConfig(**{**_TWIN, **twin}))


def test_an_anchored_ascending_grid_on_a_degradation_only_twin_loads() -> None:
    held = _schema()
    assert held.levels == [1.0, 1.25, 1.5, 1.75] and held.twin.marker_type == "none"


@pytest.mark.parametrize(
    ("levels", "match"),
    [
        ((1.5, 2.0), "omit 1.0"),
        ((1.0, 2.0, 1.5), "strictly increasing"),
        ((1.0, 1.0), "strictly increasing"),
        ((0.5, 1.0), "below 1.0"),
        ((1.0, float("inf")), "finite and positive"),
        ((0.0, 1.0), "finite and positive"),
    ],
)
def test_a_grid_without_its_anchor_or_order_is_refused(levels, match) -> None:
    with pytest.raises(ValidationError, match=match):
        _schema(levels)


@pytest.mark.parametrize(
    ("twin", "match"),
    [
        ({"marker_type": "gaussian"}, "marker_type"),
        ({"enable_undersampling": True}, "enable_undersampling"),
        ({"enabled": False}, "enabled is false"),
        ({"apply_as_transform": True}, "apply_as_transform"),
        (
            {"theta_prior": {"axes": {"noise": {"family": "fixed", "low": 1.0}}}},
            "theta_prior is set",
        ),
        ({"degradation_schedules": {"noise": "linear"}}, "degradation_schedules"),
        ({"degradation_ranges": {"noise": (0.0, 0.5)}}, "degradation_ranges"),
        ({"degradation_ranges": {"noise": (0.0, 1.0)}}, "degradation_ranges"),
        ({"progressive_degradations": ["noise", "rician"]}, r"non-native operators \['rician'\]"),
        (
            {
                "enable_undersampling": True,
                "acceleration": 4.0,
                "ood_acceleration_range": [8.0],
                "mask_axis": "phase",
            },
            "ood_acceleration_range",
        ),
    ],
)
def test_a_twin_that_does_more_than_degrade_is_refused(twin, match) -> None:
    with pytest.raises(ValidationError, match=match):
        _schema(**twin)


def test_native_progressive_degradations_load() -> None:
    assert _schema(progressive_degradations=["noise", "motion"]).twin.progressive_degradations


def test_the_twin_is_read_only_under_the_gate() -> None:
    held = _schema()
    gates = ValidationGatesConfigSchema(held_out_severity_eval=True, held_out_twin=held)
    assert gates.held_out_twin is held
    with pytest.raises(ValidationError, match="held_out_twin is read only with"):
        ValidationGatesConfigSchema(held_out_twin=held)


@pytest.mark.parametrize(
    ("gates", "match"),
    [
        ({"held_out_severity_eval": True}, "declares no levels"),
        ({"held_out_severity_eval": True, "held_out_severity_grid": []}, "declares no levels"),
        ({"held_out_severity_grid": [1.5]}, "held_out_severity_grid is read only with"),
        ({"held_out_severity_grid": []}, "held_out_severity_grid is read only with"),
        ({"held_out_severity_axes": ["noise"]}, "held_out_severity_axes is read only with"),
        (
            {"held_out_severity_eval": True, "held_out_twin": "twin",
             "held_out_severity_axes": ["noise"]},
            "held_out_severity_axes is read only with",
        ),
    ],
)
def test_the_switch_and_its_levels_are_declared_together(gates, match) -> None:
    if gates.get("held_out_twin") == "twin":
        gates = {**gates, "held_out_twin": _schema()}
    with pytest.raises(ValidationError, match=match):
        ValidationGatesConfigSchema(**gates)


def test_the_gate_off_with_nothing_declared_loads() -> None:
    assert not ValidationGatesConfigSchema().held_out_severity_eval


def test_the_retired_model_kwargs_grid_is_refused_naming_the_gate_key() -> None:
    from spectramr.config.schemas.model import ModelConfigSchema

    with pytest.raises(ValidationError, match=r"validation\.gates\.held_out_severity_grid"):
        ModelConfigSchema(model_kwargs={"digital_twin_kwargs": {"held_out_severity_grid": [64]}})
