"""The assembler resolves the strategy once and every fact names its sources."""

from __future__ import annotations

from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.validation.plan_facts import facts
from spectramr.infrastructure.validation.plan_facts.facts import extract_facts


def test_a_real_arm_resolves_to_the_factory_class(ssdu_settings) -> None:
    arm = extract_facts(ssdu_settings)
    cls = TrainingStrategyFactory().get_strategy_class(ssdu_settings)
    assert arm.strategy.resolved == f"{cls.__module__}.{cls.__qualname__}"


def test_the_strategy_class_is_resolved_once_and_passed_down(ssdu_settings, monkeypatch) -> None:
    calls: list[object] = []
    real = facts.strategy_fact

    def counting(settings):
        calls.append(settings)
        return real(settings)

    seen: list[type | None] = []
    real_loss = facts.loss_fact
    monkeypatch.setattr(facts, "strategy_fact", counting)
    monkeypatch.setattr(facts, "loss_fact", lambda s, cls: seen.append(cls) or real_loss(s, cls))
    arm = extract_facts(ssdu_settings)
    assert len(calls) == 1
    assert seen and f"{seen[0].__module__}.{seen[0].__qualname__}" == arm.strategy.resolved


def test_every_fact_names_its_sources(ssdu_settings) -> None:
    arm = extract_facts(ssdu_settings)
    for part in (arm.strategy, arm.losses, arm.metrics):
        assert part.sources


def test_the_json_rendering_is_plain_data_and_stable(ssdu_settings) -> None:
    import json

    first = extract_facts(ssdu_settings).to_json()
    assert set(first) >= {"strategy", "losses", "metrics", "model", "schedule", "domain"}
    assert isinstance(first["strategy"]["in_table"], list)
    assert json.dumps(first) == json.dumps(extract_facts(ssdu_settings).to_json())
