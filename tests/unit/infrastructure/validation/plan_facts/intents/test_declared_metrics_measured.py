"""``declared_metrics_measured``: ``metrics.compute`` and the flags, judged by metric selection."""

from __future__ import annotations

from dataclasses import replace

from spectramr.infrastructure.validation.plan_facts.intents.declared_metrics_measured import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean


def test_every_name_and_flag_is_passed_to_the_model() -> None:
    out = render(clean(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert out.claim.count("MS.Name{") == 2 and out.claim.count("MS.Flag{") == 1


def test_no_metric_fact_is_unverified() -> None:
    assert isinstance(render(replace(clean(), metrics=None), Ids()), Unverified)
