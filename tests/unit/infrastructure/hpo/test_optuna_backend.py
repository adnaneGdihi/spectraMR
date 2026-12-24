"""Optuna backend: explicit directions, a closed sampler/pruner vocabulary, and suggestion kinds."""

from __future__ import annotations

from types import SimpleNamespace

import optuna
import pytest

from spectramr.infrastructure.hpo.optuna_backend import (
    PRUNERS,
    SAMPLERS,
    SUGGEST,
    create_study,
    suggest_params,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _best(direction: str) -> float:
    study = create_study("toy", [direction], "tpe", seed=0, pruner="none")
    study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=40)
    return study.best_trial.value


def test_maximise_picks_the_highest_value():
    assert _best("maximize") > 0.9


def test_minimise_picks_the_lowest_value():
    assert _best("minimize") < 0.1


@pytest.mark.parametrize("directions", [[], ["up"], ["maximize", "sideways"]])
def test_bad_directions_raise(directions):
    with pytest.raises(ValueError, match="directions must be"):
        create_study("toy", directions, "tpe", seed=0, pruner="none")


def test_unknown_sampler_and_pruner_raise_and_none_is_a_nop_pruner():
    with pytest.raises(ValueError, match="Unknown sampler"):
        create_study("toy", ["minimize"], "nsga2", seed=0, pruner="none")
    with pytest.raises(ValueError, match="Unknown pruner"):
        create_study("toy", ["minimize"], "tpe", seed=0, pruner="threshold")
    assert isinstance(PRUNERS["none"](None), optuna.pruners.NopPruner)
    assert set(SAMPLERS) == {"tpe", "random", "cmaes", "nsgaii"}


def test_every_kind_suggests_a_value_inside_its_bounds():
    space = {
        "a": SimpleNamespace(kind="uniform", low=0.0, high=1.0, choices=None),
        "b": SimpleNamespace(kind="loguniform", low=1e-5, high=1e-2, choices=None),
        "c": SimpleNamespace(kind="int_uniform", low=2, high=9, choices=None),
        "d": SimpleNamespace(kind="int_loguniform", low=1, high=64, choices=None),
        "e": SimpleNamespace(kind="categorical", low=None, high=None, choices=("x", "y")),
    }
    assert set(SUGGEST) == {"uniform", "loguniform", "int_uniform", "int_loguniform", "categorical"}
    got = suggest_params(
        optuna.trial.FixedTrial({"a": 0.5, "b": 1e-3, "c": 4, "d": 8, "e": "y"}), space
    )
    assert got == {"a": 0.5, "b": 1e-3, "c": 4, "d": 8, "e": "y"}


def test_an_unknown_distribution_kind_raises():
    with pytest.raises(KeyError):
        suggest_params(
            optuna.trial.FixedTrial({}),
            {"a": SimpleNamespace(kind="pareto", low=0, high=1, choices=None)},
        )
