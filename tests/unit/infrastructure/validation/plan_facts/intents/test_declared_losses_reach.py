"""``declared_losses_reach``: every active declared loss, judged by the loss-list model."""

from __future__ import annotations

from dataclasses import replace

from spectramr.infrastructure.validation.plan_facts.intents.declared_losses_reach import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean


def test_every_entry_is_judged() -> None:
    out = render(clean(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME and out.partial is None
    assert out.claim.count("L.verdict(") == len(clean().losses.entries)


def test_an_undeclared_list_makes_the_claim_partial_not_proven() -> None:
    facts = clean()
    entry = ("complex_losses", "l2", "l2", True, None)
    facts = replace(facts, losses=replace(facts.losses, entries=(*facts.losses.entries, entry)))
    out = render(facts, Ids())
    assert out.partial is not None and "complex_losses" in out.partial
    assert "L.Unknown{}" not in out.claim and out.claim.count("L.verdict(") == 2


def test_no_loss_fact_is_unverified() -> None:
    assert isinstance(render(replace(clean(), losses=None), Ids()), Unverified)
