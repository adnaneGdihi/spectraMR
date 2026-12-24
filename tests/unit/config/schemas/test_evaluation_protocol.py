"""SPEC-LIFECYCLE-001 U6/U8/U10/H6-H9: the evaluation-protocol declarations (green shape tests)."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.enums import GroupAxis, ShiftAxis
from spectramr.config.schemas.evaluation_protocol import (
    HALLUCINATION_METRICS,
    DriftConfig,
    EnsembleSpec,
    EvaluationProtocolSchema,
    ShiftTuple,
)


def test_shift_axis_has_exactly_the_seven_axes():
    assert {a.value for a in ShiftAxis} == {
        "field", "vendor", "acceleration", "mask", "snr", "anatomy", "motion",
    }  # fmt: skip


def test_shift_axis_shares_spellings_with_group_axis():
    assert {"field", "vendor", "anatomy"} <= {a.value for a in GroupAxis} & {
        a.value for a in ShiftAxis
    }


def test_an_unknown_shift_axis_raises():
    with pytest.raises(ValueError):
        ShiftAxis("contrast")


def test_shift_tuple_fields_are_the_axis_values():
    assert set(ShiftTuple.model_fields) == {a.value for a in ShiftAxis}


@pytest.mark.parametrize(
    "build",
    [
        lambda: ShiftTuple(field=3.0, bogus=1),
        lambda: EnsembleSpec(name="e", replicate_group="g", bogus=1),
        lambda: DriftConfig(bogus=1),
        lambda: EvaluationProtocolSchema(bogus=1),
    ],
)
def test_every_block_forbids_extras(build):
    with pytest.raises(ValidationError):
        build()


def test_blocks_are_frozen():
    with pytest.raises(ValidationError):
        EvaluationProtocolSchema().final = True


def test_protocol_defaults_match_the_knob_table():
    p = EvaluationProtocolSchema()
    assert (p.final, p.min_seeds, p.shift_axes, p.ensembles) == (False, 3, [], [])
    assert (p.drift.window, p.drift.delta) == (50, 0.01)


def test_min_seeds_is_at_least_three():
    with pytest.raises(ValidationError):
        EvaluationProtocolSchema(min_seeds=2)


@pytest.mark.parametrize("kw", [{"window": 19}, {"delta": 0.0}, {"delta": 0.5}])
def test_drift_bounds(kw):
    with pytest.raises(ValidationError):
        DriftConfig(**kw)


def test_ensemble_residency_is_closed():
    with pytest.raises(ValidationError):
        EnsembleSpec(name="e", replicate_group="g", residency="gpu")
    assert EnsembleSpec(name="e", replicate_group="g").residency == "auto"


def test_shift_axes_reject_unknown_spellings():
    with pytest.raises(ValidationError):
        EvaluationProtocolSchema(shift_axes=["contrast"])


def test_hallucination_metrics_is_the_s4_pair():
    assert frozenset({"nse_hall", "eta_null"}) == HALLUCINATION_METRICS


def test_the_protocol_is_mounted_on_the_campaign_schema_and_off_by_default():
    # Pins the new behaviour: H6-H8 mount `campaign.protocol` (absent = no protocol).
    assert CampaignConfigSchema.model_fields["protocol"].default is None


def test_ensemble_names_must_be_distinct():
    spec = {"name": "e", "replicate_group": "g"}
    assert EvaluationProtocolSchema(ensembles=[spec]).ensembles[0].residency == "auto"
    with pytest.raises(ValidationError, match="distinct"):
        EvaluationProtocolSchema(ensembles=[spec, {**spec, "replicate_group": "h"}])
