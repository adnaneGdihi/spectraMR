"""SPEC-LIFECYCLE-001 H6-H8: seeds, shift tags and effective robustness."""

import pytest

from spectramr.config.schemas.enums import ShiftAxis
from spectramr.config.schemas.evaluation_protocol import EvaluationProtocolSchema, ShiftTuple
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.reporting.evaluation_protocol import (
    effective_robustness,
    n_seeds_column,
    refuse_final_with_fewer_seeds,
    stamp_shift_tuple,
)


# --- H6 ----------------------------------------------------------------------------------------
def test_a_final_protocol_with_two_seeds_is_refused():
    with pytest.raises(ConfigurationError, match="min_seeds"):
        refuse_final_with_fewer_seeds(EvaluationProtocolSchema(final=True), {"g": 2})


def test_a_non_final_protocol_keeps_the_existing_floor():
    refuse_final_with_fewer_seeds(EvaluationProtocolSchema(final=False), {"g": 2})


def test_the_n_seeds_column_counts_distinct_seeds_per_method():
    rows = [{"method": "a", "seed": s} for s in (1, 2)] + [
        {"method": "b", "seed": s} for s in (1, 2, 3)
    ]
    out = n_seeds_column(rows)
    assert {r["method"]: r["n_seeds"] for r in out} == {"a": 2, "b": 3}


# --- H7 ----------------------------------------------------------------------------------------
def test_stamping_adds_one_shift_column_per_axis():
    row = stamp_shift_tuple({"method": "a"}, ShiftTuple(field=3.0, vendor="siemens"))
    assert {f"shift_{a.value}" for a in ShiftAxis} <= set(row) and row["shift_field"] == 3.0


# --- H8 ----------------------------------------------------------------------------------------
def test_effective_robustness_with_two_baselines_raises():
    ids = {"b1": 30.0, "b2": 32.0, "m": 34.0}
    with pytest.raises(ConfigurationError, match="at least 3"):
        effective_robustness(ids, ids, ("b1", "b2"), bounded_unit_interval=False)


def test_effective_robustness_is_zero_on_the_baseline_line_and_positive_above_it():
    ids = {"b1": 28.0, "b2": 30.0, "b3": 32.0, "m": 34.0}
    ood = {"b1": 24.0, "b2": 26.0, "b3": 28.0, "m": 33.0}  # baselines: ood = id - 4
    res = effective_robustness(ids, ood, ("b1", "b2", "b3"), bounded_unit_interval=False)
    assert res.er["b2"] == pytest.approx(0.0, abs=1e-9) and res.er["m"] == pytest.approx(3.0)


def test_a_method_under_three_seeds_is_marked():
    rows = [{"method": "a", "seed": s} for s in (1, 2)] + [
        {"method": "b", "seed": s} for s in (1, 2, 3)
    ]
    assert {r["method"]: r["under_seeded"] for r in n_seeds_column(rows)} == {"a": True, "b": False}


def test_a_bounded_metric_is_fitted_on_the_logit_scale():
    ids = {"b1": 0.6, "b2": 0.7, "b3": 0.8, "m": 0.9}
    res = effective_robustness(ids, ids, ("b1", "b2", "b3"), bounded_unit_interval=True)
    assert res.er["m"] == pytest.approx(0.0, abs=1e-9)  # ood == id: on the identity line
    with pytest.raises(ConfigurationError, match="bounded"):
        effective_robustness(
            {**ids, "m": 1.0}, {**ids, "m": 1.0}, ("b1", "b2", "b3"), bounded_unit_interval=True
        )
