import pytest

from spectramr.config.schemas.stress_test import StressSpecSchema
from spectramr.pipelines.stress_conditions import conditions_of, merged

AXES = {
    "field": {"low": {"scanner": {"field_t": 0.3}}},
    "noise": {"a": {"scanner": {"snr0": {"brain": 2}}}, "b": {"scanner": {"snr0": {"brain": 4}}}},
}


def _spec(**kw):
    return StressSpecSchema.model_validate({"axes": AXES} | kw)


def test_one_thing_changes_at_a_time_from_the_nominal_one():
    found = conditions_of(_spec(), None)
    assert [c.name for c in found] == ["nominal", "field=low", "noise=a", "noise=b"]
    assert found[0].change == {} and found[2].change == {"scanner": {"snr0": {"brain": 2}}}


def test_a_grid_is_every_combination_and_axes_select():
    names = [c.name for c in conditions_of(_spec(grid=True), None)]
    assert len(names) == 6 and "field=low+noise=b" in names
    assert [c.name for c in conditions_of(_spec(), ["noise"])] == ["nominal", "noise=a", "noise=b"]
    with pytest.raises(ValueError, match="not axes"):
        conditions_of(_spec(), ["coil"])


def test_two_axes_of_a_grid_may_not_set_the_same_value():
    clash = AXES | {"other": {"c": {"scanner": {"field_t": 3.0}}}}
    with pytest.raises(ValueError, match="another axis"):
        conditions_of(_spec(axes=clash, grid=True), None)


def test_merged_keeps_what_the_change_does_not_name():
    assert merged({"s": {"a": 1, "b": 2}}, {"s": {"b": 3}}) == {"s": {"a": 1, "b": 3}}
