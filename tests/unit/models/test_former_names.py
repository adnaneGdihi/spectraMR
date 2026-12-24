"""The frozen former-model-name table: read only to name a replacement in an error."""

from __future__ import annotations

import re

import pytest

from spectramr.models.errors import ModelCreationError
from spectramr.models.factories.model_factory import ModelFactory
from spectramr.models.former_names import RETIRED_MODEL_NAMES, retired_model_hint
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import MODEL_REGISTRY


def test_no_former_name_is_registered() -> None:
    populate_model_registry()
    assert {n for n in RETIRED_MODEL_NAMES if n in MODEL_REGISTRY} == set()


@pytest.mark.parametrize("former", sorted(RETIRED_MODEL_NAMES))
def test_a_former_name_raises_naming_its_replacement(former: str) -> None:
    populate_model_registry()
    with pytest.raises(ModelCreationError, match=re.escape(f"use {RETIRED_MODEL_NAMES[former]}")):
        ModelFactory().create_generator(former)


def test_another_name_gets_no_hint() -> None:
    assert retired_model_hint("no_such_model") == ""
