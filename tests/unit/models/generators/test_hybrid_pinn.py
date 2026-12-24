"""HybridQMapGenerator refuses test-time-optimisation knobs it cannot run (#2307)."""

from __future__ import annotations

import pytest

from spectramr.models.generators.hybrid_pinn import HybridQMapGenerator


@pytest.mark.parametrize(
    "knob", [{"enable_tto": True}, {"tto_steps": 5}, {"tto_lambda_div_free": 1.0}]
)
def test_tto_knobs_raise_instead_of_being_absorbed(knob: dict) -> None:
    with pytest.raises(ValueError, match="test-time optimisation"):
        HybridQMapGenerator(input_dim=1, feature_dim=8, **knob)


def test_without_tto_knobs_the_model_builds() -> None:
    model = HybridQMapGenerator(in_channels=2, feature_dim=8)
    assert model.input_dim == 2


def test_the_constructor_is_the_one_enforcer_and_names_the_new_block() -> None:
    """The ``OPTION_SCHEMA`` copy of the rule is gone; the raise points at its replacement."""
    assert not hasattr(HybridQMapGenerator, "OPTION_SCHEMA")
    with pytest.raises(ValueError, match=r"validation\.scoring\.test_time_optimization"):
        HybridQMapGenerator(input_dim=1, feature_dim=8, enable_tto=True)
