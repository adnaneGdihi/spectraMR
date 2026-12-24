"""The loss fact records each declared entry and the strategy's folding for its list."""

from __future__ import annotations

from spectramr.infrastructure.training.strategies.loss_folding import list_folding
from spectramr.infrastructure.validation.plan_facts.losses import loss_fact
from spectramr.infrastructure.validation.plan_facts.strategy import strategy_fact


def test_entries_carry_the_strategy_folding(ssdu_settings) -> None:
    _, cls = strategy_fact(ssdu_settings)
    fact = loss_fact(ssdu_settings, cls)
    folding = list_folding(cls)
    assert fact.entries
    for lst, _raw, _canon, _registered, fold in fact.entries:
        assert fold == folding[lst]


def test_no_strategy_leaves_every_list_undeclared(ssdu_settings) -> None:
    fact = loss_fact(ssdu_settings, None)
    assert all(e[4] is None for e in fact.entries) and fact.inline == frozenset()
