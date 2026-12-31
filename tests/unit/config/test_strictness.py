"""Unit tests for the shared strictness bases (``schemas/strictness.py``)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.strictness import (
    DeadKeySchema,
    NamedKeySchema,
    StrategySchema,
    StrictSchema,
)


class _Strict(StrictSchema):
    a: int = 1


class _Named(NamedKeySchema):
    alpha: int = 1


class _Dead(DeadKeySchema):
    DEAD_KEYS = frozenset({"old"})
    a: int = 1


class _Strategy(StrategySchema):
    a: int = 1


def test_strict_rejects_unknown_key():
    with pytest.raises(ValidationError):
        _Strict(a=1, unknown=2)


def test_named_rejects_every_unknown_key_and_suggests_the_closest():
    with pytest.raises(ValidationError) as exc:
        _Named(alphaa=1, zzz=2)
    assert "no setting 'alphaa' (did you mean 'alpha'?), 'zzz';" in str(exc.value)


def test_a_listed_dead_key_is_dropped_and_any_other_is_refused():
    inst = _Dead(a=1, old=2)
    assert inst.a == 1
    assert not hasattr(inst, "old")  # dropped, not stored
    with pytest.raises(ValidationError, match="no setting 'unknown'"):
        _Dead(a=1, old=2, unknown=3)


def test_strategy_keeps_unknown_key():
    inst = _Strategy(a=1, unknown=2)
    assert inst.a == 1
    assert inst.unknown == 2  # forwarded for downstream getattr access


@pytest.mark.parametrize("base", [_Strict, _Dead, _Strategy])
def test_all_bases_are_frozen(base):
    inst = base(a=1)
    with pytest.raises(ValidationError):  # frozen → mutation raises
        inst.a = 2


@pytest.mark.parametrize(
    "base,expected",
    [
        (StrictSchema, "forbid"),
        (NamedKeySchema, "forbid"),
        (DeadKeySchema, "ignore"),
        (StrategySchema, "allow"),
    ],
)
def test_extra_policy_matches_tier(base, expected):
    assert base.model_config.get("extra") == expected
    assert base.model_config.get("frozen") is True
    assert base.model_config.get("protected_namespaces") == ()


def test_protected_namespace_disabled_allows_model_fields():
    # A field named model_* must not warn under the bases.
    class _WithModelField(StrictSchema):
        model_type: str = "unet"

    assert _WithModelField().model_type == "unet"
