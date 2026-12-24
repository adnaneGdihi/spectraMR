"""Schema lookups behind the override parser."""

from __future__ import annotations

from spectramr.config.overrides_schema import _destination_rejects_none, _models_in
from spectramr.config.schemas.model import ModelConfigSchema


def test_models_in_sees_through_optional() -> None:
    assert _models_in(ModelConfigSchema | None) == [ModelConfigSchema]
    assert _models_in(int) == []


def test_an_unresolvable_path_keeps_the_none_parse() -> None:
    assert _destination_rejects_none(["no_such_block", "no_such_key"]) is False
