"""Capability queries and the rejected-name table live beside the registry, not in it."""

import pytest

from spectramr.models.registry_capability_queries import (
    list_models_with_capability,
    model_supports,
)
from spectramr.models.registry_rejected import REJECTED_NAMES


def test_unknown_capability_raises_and_unknown_model_is_false() -> None:
    with pytest.raises(ValueError, match="Unknown model capability"):
        model_supports("no_such_model", "not_a_flag")
    assert model_supports("no_such_model", "accepts_complex") is False


def test_list_models_with_capability_agrees_with_model_supports() -> None:
    names = list_models_with_capability("accepts_complex")
    assert all(model_supports(n, "accepts_complex") for n in names)


def test_rejected_names_carry_a_rationale() -> None:
    assert REJECTED_NAMES and all(REJECTED_NAMES.values())
