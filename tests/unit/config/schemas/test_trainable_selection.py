"""Shape tests of ``TrainableSelectionSchema`` (SPEC-LIFECYCLE-001 F1); green, no behaviour."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.optimization import OptimizationConfigSchema
from spectramr.config.schemas.trainable_selection import TrainableSelectionSchema


def test_defaults_are_a_noop_selection() -> None:
    s = TrainableSelectionSchema()
    assert (s.mode, s.train, s.expected_count, s.max_trainable_fraction) == ("all", [], None, None)
    assert s.freeze_norm_statistics is True


def test_field_set_is_exactly_the_declared_one() -> None:
    assert set(TrainableSelectionSchema.model_fields) == {
        "mode",
        "train",
        "expected_count",
        "max_trainable_fraction",
        "freeze_norm_statistics",
    }


def test_schema_is_frozen_and_forbids_extras() -> None:
    s = TrainableSelectionSchema()
    with pytest.raises(ValidationError):
        s.mode = "select"
    with pytest.raises(ValidationError):
        TrainableSelectionSchema(lr=1.0)


@pytest.mark.parametrize(
    "selector",
    [{"prefix": "a", "regex": "b"}, {"role": "x", "prefix": "a"}, {}, {"glob": "a*"}],
)
def test_a_selector_must_carry_exactly_one_key(selector) -> None:
    with pytest.raises(ValidationError):
        TrainableSelectionSchema(mode="select", train=[selector])


@pytest.mark.parametrize("selector", [{"prefix": "a"}, {"regex": "a.*"}, {"role": "film"}])
def test_each_selector_shape_is_accepted(selector) -> None:
    assert len(TrainableSelectionSchema(mode="select", train=[selector]).train) == 1


def test_select_without_a_selector_raises() -> None:
    with pytest.raises(ValidationError):
        TrainableSelectionSchema(mode="select")


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_fraction_outside_zero_one_raises(fraction) -> None:
    with pytest.raises(ValidationError):
        TrainableSelectionSchema(max_trainable_fraction=fraction)


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValidationError):
        TrainableSelectionSchema(mode="some")


def test_mounted_on_the_optimization_config() -> None:
    cfg = OptimizationConfigSchema(trainable={"mode": "select", "train": [{"role": "film"}]})
    assert cfg.trainable.train[0].role == "film"
    assert OptimizationConfigSchema().trainable.mode == "all"
