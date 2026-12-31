"""The defaults and dropped arguments of the generators that have any."""

from __future__ import annotations

import pytest

from spectramr.models.construction.generator_params import _DEFAULTS, _DROPPED, map_generator_params
from spectramr.models.construction.lookup import generator_class


def test_a_model_without_a_rule_keeps_every_argument() -> None:
    """experiment_41 declared ``hidden_channels`` for PIMN and it was dropped without a word."""
    given = {"hidden_channels": 64, "num_iterations": 3}
    assert map_generator_params("pimn", given) == given


@pytest.mark.parametrize("model_type", ["score_based_diffusion", "score_based_diffusion_generator"])
def test_score_sde_knobs_reach_the_score_generator(model_type: str) -> None:
    mapped = map_generator_params(
        model_type, {"sde_type": "vesde", "sigma_min": 0.01, "sigma_max": 50.0, "features": [8]}
    )
    assert mapped == {"sde_type": "vesde", "sigma_min": 0.01, "sigma_max": 50.0}


def test_a_given_argument_wins_over_the_default() -> None:
    mapped = map_generator_params("enhanced_deep_unet", {"dropout": 0.5, "features": [8]})
    assert mapped["dropout"] == 0.5 and mapped["model_channels"] == 128
    assert "features" not in mapped


def test_the_arguments_passed_in_are_not_changed() -> None:
    given = {"features": [8]}
    map_generator_params("unetr", given)
    assert given == {"features": [8]}


def test_every_rule_names_a_registered_generator() -> None:
    assert [n for n in {*_DEFAULTS, *_DROPPED} if generator_class(n) is None] == []
