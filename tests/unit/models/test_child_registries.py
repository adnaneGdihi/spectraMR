"""The ``model`` child registry: names, roles, schemas and a build through the model factory."""

from __future__ import annotations

import pytest

from spectramr.models.child_registries import CHILD_REGISTRIES
from tests.utils.tiny_children import TinyStrict, register_tiny


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def test_the_model_registry_lists_roles_and_schemas() -> None:
    registry = CHILD_REGISTRIES["model"]
    assert "_tiny_strict" in registry.names() and "complex_unet" in registry.names()
    assert registry.role_of("_tiny_disc") == "discriminator"
    assert (
        registry.schema("_tiny_strict").strict and registry.schema("_tiny_loose").accepts_var_kwargs
    )
    with pytest.raises(ValueError, match="not found in registry"):
        registry.schema("_nope")


def test_build_goes_through_the_factory_for_a_generator() -> None:
    child = CHILD_REGISTRIES["model"].build(
        "_tiny_strict", {"in_channels": 2, "out_channels": 1}, role="generator"
    )
    assert isinstance(child, TinyStrict)
