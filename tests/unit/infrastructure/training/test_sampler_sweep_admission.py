"""``sampler_sweep_admission``: one planted shape per row, the row order, and the adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.sampler_sweep import SweepFacts
from spectramr.infrastructure.training.sampler_sweep_admission import (
    REASONS,
    refuse_sampler_sweep_at_launch,
    sampler_sweep_admission,
    sweep_admission_from_run,
)

_OK = {
    "axis": "nfe",
    "values": (4.0, 16.0),
    "test_set_declared": True,
    "calibration_owns_test": False,
    "field_guided": False,
    "guidance_trained": False,
    "step_consumer": "pixel_epsilon_ddim",
    "max_nfe": 1000,
    "deterministic": True,
}
_CFG_OK = {
    **_OK,
    "axis": "cfg",
    "values": (1.0, 3.0),
    "field_guided": True,
    "guidance_trained": True,
}


@pytest.mark.parametrize(
    ("base", "change", "key"),
    [
        (_OK, {"values": (16.0, 4.0)}, "not_increasing"),
        (_OK, {"test_set_declared": False}, "no_test_set"),
        (_OK, {"calibration_owns_test": True}, "calibration_owns_test"),
        (_CFG_OK, {"field_guided": False}, "cfg_not_field_guided"),
        (_CFG_OK, {"guidance_trained": False}, "cfg_null_path_untrained"),
        (_OK, {"step_consumer": None}, "no_step_parameter"),
        (_OK, {"values": (4.0, 1001.0)}, "nfe_above_horizon"),
        (_OK, {"deterministic": False}, "nondeterministic"),
        (_CFG_OK, {"deterministic": False}, "nondeterministic"),
    ],
)
def test_each_row_refuses_its_planted_shape(base, change, key) -> None:
    verdict = sampler_sweep_admission(**{**base, **change})
    assert (verdict.admitted, verdict.key, verdict.reason) == (False, key, REASONS[key])


def test_admitted_shapes() -> None:
    assert sampler_sweep_admission(**_OK).admitted
    assert sampler_sweep_admission(**_CFG_OK).admitted
    # the horizon is unknown: no bound to refuse on
    assert sampler_sweep_admission(**{**_OK, "max_nfe": None, "values": (5000.0,)}).admitted
    # each axis ignores the other axis's facts
    assert sampler_sweep_admission(**{**_CFG_OK, "step_consumer": None}).admitted
    assert sampler_sweep_admission(**{**_OK, "field_guided": True}).admitted


def test_rows_are_ordered() -> None:
    every_refusal = {
        **_OK,
        "test_set_declared": False,
        "calibration_owns_test": True,
        "step_consumer": None,
        "deterministic": False,
    }
    assert sampler_sweep_admission(**every_refusal).key == "no_test_set"
    assert sampler_sweep_admission(**{**every_refusal, "values": ()}).key == "empty_grid"
    tail = {**_OK, "step_consumer": None, "deterministic": False}
    assert sampler_sweep_admission(**tail).key == "no_step_parameter"


def _config(sweep, *, test_pass="train_end"):
    return SimpleNamespace(
        validation=SimpleNamespace(sampling=SimpleNamespace(sweep=sweep)),
        data=SimpleNamespace(source=SimpleNamespace(test_pass=test_pass)),
    )


class _Strategy:
    def __init__(self, facts: SweepFacts) -> None:
        self._facts = facts

    def sampler_sweep_facts(self) -> SweepFacts:
        return self._facts


_STEPS = SweepFacts(step_consumer="x", deterministic=True, max_nfe=8)


@pytest.fixture
def _declared(monkeypatch) -> None:
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.directors.test_split.declares_test_set",
        lambda config: True,
    )


def _launch(config, strategy, *, sanity=False, validate_only=False):
    return refuse_sampler_sweep_at_launch(
        config, strategy, is_sanity_check=sanity, validate_only=validate_only
    )


@pytest.mark.usefixtures("_declared")
def test_adapter_reads_the_run_and_stamps_where_the_sweep_runs() -> None:
    sweep = SimpleNamespace(axis="nfe", values=(4, 8))
    strat = _Strategy(_STEPS)
    assert sweep_admission_from_run(_config(None), strat) is None
    assert _launch(_config(None), strat) is None
    plan = _launch(_config(sweep), strat)
    assert plan == {
        "axis": "nfe",
        "values": [4.0, 8.0],
        "step_consumer": "x",
        "strategy": "_Strategy",
        "runs_in": "train_end",
    }
    deferred = _config(sweep, test_pass="infer")
    assert _launch(deferred, strat)["runs_in"] == "infer"
    assert _launch(deferred, strat, validate_only=True)["runs_in"] == "this_pass"
    assert _launch(_config(sweep), strat, sanity=True)["runs_in"] == "none"


@pytest.mark.usefixtures("_declared")
def test_a_launch_that_skips_the_test_pass_still_judges_the_sweep() -> None:
    sweep = SimpleNamespace(axis="nfe", values=(4, 8))
    for kwargs, config in (
        ({"sanity": True}, _config(sweep)),
        ({}, _config(sweep, test_pass="infer")),
    ):
        # a strategy that publishes no facts takes no step count
        with pytest.raises(ValueError, match="no_step_parameter"):
            _launch(config, object(), **kwargs)
        assert _launch(config, _Strategy(_STEPS), **kwargs) is not None
