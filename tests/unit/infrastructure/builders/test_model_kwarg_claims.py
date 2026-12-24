"""Planted precedence for ``taken_by``: which owner takes a ``model_kwargs`` key before its schema."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.builders.kwarg_fate import FateKind
from spectramr.infrastructure.builders.model_kwarg_claims import (
    KeyClaims,
    states_readership,
    taken_by,
)
from spectramr.models.closed_kwargs import closed_kwargs_params
from spectramr.models.constructor_schema import Declaration

NAMED, SWALLOWED = Declaration.NAMED, Declaration.SWALLOWED


def _kind(claims: KeyClaims, decl: Declaration = NAMED) -> FateKind | None:
    taken = taken_by("k", claims, decl)
    return None if taken is None else taken.fate.kind


def test_a_key_no_owner_takes_goes_to_the_schema() -> None:
    assert taken_by("k", KeyClaims(), NAMED) is None
    assert taken_by("k", KeyClaims(), SWALLOWED) is None


@pytest.mark.parametrize(
    ("claims", "who"),
    [
        (KeyClaims(refusal="no"), "no"),
        (KeyClaims(model_field=(True, "1")), "the factory passes model.*"),
        (KeyClaims(model_field=(False, "1")), "overridden by model.k=1"),
        (KeyClaims(ssot_owner="data.n"), "resolve_generator_kwargs sets it"),
        (KeyClaims(resolved=False), "an SSOT block owns it"),
    ],
)
def test_an_owner_outside_the_constructor_refuses_even_a_named_key(claims, who) -> None:
    taken = taken_by("k", claims, NAMED)
    assert taken.fate.kind is FateKind.REFUSED and who in (taken.fate.reason or "")


def test_the_constructors_own_refusal_outranks_every_other_owner() -> None:
    claims = KeyClaims(refusal="no", model_field=(False, "1"), ssot_owner="data.n")
    taken = taken_by("k", claims, NAMED)
    assert taken.own and taken.fate.reason == "no"


def test_a_folded_key_is_delivered_and_outranks_the_builder() -> None:
    claims = KeyClaims(folded_into="b", builder_reads=True)
    assert _kind(claims, SWALLOWED) is FateKind.DELIVERED


def test_a_row_decides_only_a_key_the_constructor_does_not_name() -> None:
    assert _kind(KeyClaims(readership=("absorbed", "o")), NAMED) is None
    assert _kind(KeyClaims(readership=("absorbed", "o")), SWALLOWED) is FateKind.REFUSED
    assert _kind(KeyClaims(readership=("read", "o")), SWALLOWED) is FateKind.DELIVERED


def test_a_row_that_states_the_key_undeclared_marks_it() -> None:
    taken = taken_by("k", KeyClaims(readership=("stripped", "o")), SWALLOWED)
    assert taken.undeclared and not taken.own
    own = taken_by("k", KeyClaims(readership=("refused", "o")), SWALLOWED)
    assert own.own and not own.undeclared


def test_a_row_that_leaves_a_named_key_unread_does_not_shield_it_from_the_builder() -> None:
    claims = KeyClaims(readership=("unread", "o"), builder_reads=True)
    assert _kind(claims, NAMED) is FateKind.REFUSED
    assert _kind(KeyClaims(builder_reads=True), NAMED) is None


def test_the_builder_and_the_strategy_take_any_key_no_owner_delivers() -> None:
    assert _kind(KeyClaims(strategy="S"), SWALLOWED) is FateKind.REFUSED
    assert taken_by("k", KeyClaims(builder_reads=True), SWALLOWED).fate.target == "ModelBuilder"
    assert _kind(KeyClaims(readership=("read", "o"), strategy="S"), SWALLOWED) is FateKind.DELIVERED


def test_a_class_states_its_readership_through_a_closed_kwargs_params() -> None:
    class Closed:
        kwargs_params = closed_kwargs_params("ClosedKwargs", ("a",))

    class Hooked:
        @staticmethod
        def model_kwarg_readership(resolved):
            return {"a": ("read", "Hooked")}

    assert states_readership(Closed) and not states_readership(int) and not states_readership(None)
    assert not states_readership(Hooked)
