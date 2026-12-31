"""The schema of a learned chain entry and the refusal of counting an effect twice."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.learned_step import (
    AXIS_CHANGES,
    QUALITIES,
    LearnedStepConfig,
    refuse_double_counting,
)
from spectramr.config.schemas.training.quality_matching import QualityMatchingConfig
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY


def _step(*provides, **kw):
    return {"model": "modl_ulf", "checkpoint": "w.pt", "provides": list(provides), **kw}


def test_every_axis_of_the_table_exists():
    assert set(AXIS_CHANGES) <= set(DEGRADATION_REGISTRY)
    assert {q for v in AXIS_CHANGES.values() for q in v} == set(QUALITIES)


def test_every_noise_axis_of_the_registry_is_classified():
    """``emi`` and ``emi_burst`` are interference: an artefact no field-to-field step provides."""
    noise = {n for n, spec in DEGRADATION_REGISTRY.items() if spec.family == "noise"}
    assert noise - {"emi", "emi_burst"} <= {n for n, v in AXIS_CHANGES.items() if "noise" in v}


@pytest.mark.parametrize(
    ("provides", "axis"),
    [("noise", "rician"), ("resolution", "gibbs"), ("noise", "resolution_snr"),
     ("contrast", "field_contrast"), ("geometry", "geometric_warp")],
)  # fmt: skip
@pytest.mark.parametrize("first", [True, False])
def test_an_axis_the_step_provides_is_refused_on_either_side(provides, axis, first):
    step = LearnedStepConfig(**_step(provides))
    with pytest.raises(ValueError, match=f"{axis}.*already provides"):
        refuse_double_counting([step, axis] if first else [axis, step])


def test_two_steps_may_not_provide_the_same():
    a, b = LearnedStepConfig(**_step("noise", "contrast")), LearnedStepConfig(**_step("noise"))
    with pytest.raises(ValueError, match="noise"):
        refuse_double_counting([a, b])
    refuse_double_counting([a, LearnedStepConfig(**_step("geometry")), "rigid_motion"])


@pytest.mark.parametrize(
    "bad",
    [{"provides": []}, {"provides": ["noise", "noise"]}, {"provides": ["sharpness"]},
     {"trainable": True}, {"training_people": "none"}, {"sha256": "abc"}, {"colour": 1}],
)  # fmt: skip
def test_an_illegal_step_raises(bad):
    with pytest.raises(ValidationError):
        LearnedStepConfig(**(_step("noise") | bad))


def _quality_matching(axes):
    goal = {"tenengrad_variance": 0.02, "brisque": 40.0}
    target = {"source": "literal", "attributes": list(goal), "override": goal}
    return QualityMatchingConfig(target=target, axes=axes, match_spacing=False)


def test_quality_matching_takes_a_step_among_its_axes():
    made = _quality_matching([_step("contrast"), "t2star_blur", "complex_gaussian"])
    assert made.physics_axes == ["t2star_blur", "complex_gaussian"]
    assert made.axes[0].model == "modl_ulf"
    with pytest.raises(ValidationError, match="already provides"):
        _quality_matching([_step("noise"), "complex_gaussian"])
    with pytest.raises(ValidationError):
        _quality_matching([_step("contrast"), "no_such_axis"])


def test_a_converter_name_fills_in_what_is_not_given():
    made = LearnedStepConfig.model_validate(
        {"converter": "diffusion", "checkpoint": "w.pt", "model_kwargs": {"width": 32}}
    )
    assert (made.model, made.runner) == ("field_velocity_unet", "field_bridge")
    assert made.model_kwargs == {"width": 32}
    with pytest.raises(ValidationError, match="not a trained network"):
        LearnedStepConfig.model_validate({"converter": "histogram", "checkpoint": "w.pt"})
