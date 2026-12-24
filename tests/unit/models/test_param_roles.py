"""Role registry (SPEC-LIFECYCLE-001 F1)."""

import subprocess
import sys

import pytest

from spectramr.models.param_roles import (
    register_param_role,
    registered_param_roles,
    resolve_param_role,
)


def test_an_unknown_role_raises_listing_the_registered_ones() -> None:
    with pytest.raises(ValueError, match="film"):
        resolve_param_role("no_such_role")


def test_the_built_in_roles_are_registered() -> None:
    assert {"linear", "conv", "norm", "lora", "film"} <= set(registered_param_roles())


def test_a_decorated_class_resolves_under_its_role() -> None:
    @register_param_role("toy_role")
    class _Toy:
        pass

    assert _Toy in resolve_param_role("toy_role")


def test_film_classes_register_when_their_module_imports() -> None:
    code = (
        "from spectramr.models.param_roles import resolve_param_role as r;"
        "import spectramr.models.blocks.field_film_modulation as m;"
        "print(m.FieldFiLMBlock in r('film'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
