"""``strategy_resolves_to_declared``: the strategy ladder, read from the strategy fact alone."""

from __future__ import annotations

from dataclasses import replace

from spectramr.infrastructure.validation.plan_facts.intents.strategy_resolves_to_declared import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean


def test_the_claim_names_the_declared_strategy() -> None:
    out = render(clean(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME and out.partial is None
    assert out.claim.startswith("named(S.select(Some{0}, None{}") and out.claim.endswith(", 0)")


def test_nothing_declared_targets_no_name() -> None:
    facts = clean()
    out = render(replace(facts, strategy=replace(facts.strategy, strategy_class=None)), Ids())
    assert out.claim.endswith(", 4294967295)")


def test_no_strategy_fact_is_unverified() -> None:
    assert isinstance(render(replace(clean(), strategy=None), Ids()), Unverified)
