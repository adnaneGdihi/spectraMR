"""``validation.sampling.sweep``: the closed axis, the grid rules, and where the block mounts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.sampler_sweep import (
    GRID_REASONS,
    SamplerSweepConfigSchema,
    sweep_grid_refusal,
)
from spectramr.config.schemas.validation import ValidationConfigSchema


@pytest.mark.parametrize(
    ("axis", "values", "key"),
    [
        ("steps", (4.0,), "unknown_axis"),
        ("nfe", (), "empty_grid"),
        ("nfe", (4.0, float("inf")), "non_finite"),
        ("cfg", (0.5, 2.0), "below_one"),
        ("nfe", (4.0, 4.0), "duplicate"),
        ("nfe", (8.0, 4.0), "not_increasing"),
        ("nfe", (4.0, 8.5), "nfe_not_integer"),
    ],
)
def test_each_grid_rule_refuses_its_shape(axis, values, key) -> None:
    assert sweep_grid_refusal(axis, values) == key
    assert key in GRID_REASONS


@pytest.mark.parametrize(("axis", "values"), [("nfe", (1.0, 4.0, 16.0)), ("cfg", (1.0, 1.5, 3.0))])
def test_valid_grids_are_admitted(axis, values) -> None:
    assert sweep_grid_refusal(axis, values) is None
    assert SamplerSweepConfigSchema(axis=axis, values=values).values == values


def test_schema_raises_on_the_grid_owner_answer() -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        SamplerSweepConfigSchema(axis="nfe", values=(16, 4))
    with pytest.raises(ValidationError):
        SamplerSweepConfigSchema(axis="guidance", values=(1,))


def test_block_mounts_under_validation_sampling_and_defaults_absent() -> None:
    assert ValidationConfigSchema().sampling.sweep is None
    val = ValidationConfigSchema(sampling={"sweep": {"axis": "cfg", "values": [1, 2]}})
    assert val.sampling.sweep.axis == "cfg"
    with pytest.raises(ValidationError):
        ValidationConfigSchema(sampling={"sweep": {"axis": "nfe", "values": [4], "x": 1}})
