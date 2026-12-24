"""The metric fact is the resolver's answer, and an unregistered name is unselected."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.validation.plan_facts.metrics import metric_fact


def test_metric_selection_is_the_resolver_answer(ssdu_settings) -> None:
    fact = metric_fact(ssdu_settings)
    assert fact.selected is not None
    declared = [m for m, _, _ in fact.compute]
    if declared:
        assert list(fact.selected) == declared


def test_an_unregistered_metric_is_recorded_as_unselected() -> None:
    fact = metric_fact(SimpleNamespace(metrics=SimpleNamespace(compute=["psnr", "pnsr"])))
    assert ("pnsr", "pnsr", False) in fact.compute and fact.selected is None


def test_a_metric_carries_the_canonical_name_the_repeat_refusal_reads() -> None:
    fact = metric_fact(SimpleNamespace(metrics=SimpleNamespace(compute=["psnr", "PSNR"])))
    assert [c for _, c, _ in fact.compute] == ["psnr", "psnr"] and fact.selected is None


def test_settings_without_a_metrics_block_raise_instead_of_defaulting() -> None:
    with pytest.raises(AttributeError):
        metric_fact(SimpleNamespace())
