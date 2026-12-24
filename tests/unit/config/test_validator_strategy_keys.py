"""Config-layer rules gate on the strategy keys the infrastructure caller resolves.

``ValidationRule.applies_to`` is matched against the arm's paradigm and declared strategy
key (``strategy_factory.strategy_keys``), not ``training.training_mode``. A value no class
declares and no table key spells would make its rule unreachable, so the vocabulary is
pinned, with a planted dead value that must be caught.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.validator_registry import (
    ValidationRule,
    ValidatorRegistry,
    get_validator_registry,
)
from spectramr.infrastructure.training.strategy_factory import (
    TrainingStrategyFactory,
    strategy_keys,
)

TABLE = TrainingStrategyFactory.STRATEGY_CLASS_PATHS


def _vocabulary() -> frozenset[str]:
    paradigms = set()
    for path in set(TABLE.values()):
        module, name = path.rsplit(".", 1)
        paradigms.add(getattr(importlib.import_module(module), name).resolve_paradigm(None))
    return frozenset(paradigms | set(TABLE))


def _dead_values(rules: list[ValidationRule]) -> list[tuple[str, str]]:
    vocab = _vocabulary()
    return [(r.name, v) for r in rules for v in r.applies_to or [] if v not in vocab]


def test_every_applies_to_value_names_a_strategy() -> None:
    assert not _dead_values(get_validator_registry().list_validators())


def test_planted_dead_applies_to_value_is_caught() -> None:
    planted = ValidationRule(
        name="planted",
        validator_fn=lambda config: [],
        category="test",
        description="",
        applies_to=["no_such_strategy"],
    )
    assert _dead_values([planted]) == [("planted", "no_such_strategy")]


def _settings(**training: object) -> SimpleNamespace:
    fields = {"strategy_class": None, "training_mode": None, **training}
    return SimpleNamespace(training=SimpleNamespace(**fields))


def test_strategy_keys_are_paradigm_and_declared_key() -> None:
    assert strategy_keys(_settings(strategy_class="gan")) == {"gan"}
    assert strategy_keys(_settings(strategy_class="graph_cold_diffusion")) == {
        "cold_diffusion",
        "graph_cold_diffusion",
    }
    assert strategy_keys(_settings()) == frozenset()


def _registry_with(rule: ValidationRule) -> ValidatorRegistry:
    registry = ValidatorRegistry()
    registry.register(rule)
    return registry


def test_rule_fires_for_a_strategy_class_only_arm() -> None:
    """A dotted strategy_class with no training_mode used to skip every gated rule."""
    rule = ValidationRule(
        name="gan_only",
        validator_fn=lambda config: ["fired"],
        category="test",
        description="",
        applies_to=["gan"],
    )
    settings = _settings(strategy_class=TABLE["gan"])
    issues = _registry_with(rule).validate({}, strategy_keys=strategy_keys(settings))
    assert issues == [("gan_only", "fired")]
    assert _registry_with(rule).validate({}, strategy_keys=frozenset({"diffusion"})) == []


@pytest.mark.parametrize(
    ("keys", "reported"),
    [(frozenset({"diffusion"}), False), (frozenset({"reconstruction"}), True)],
)
def test_ksd_rule_reports_a_non_generative_strategy(keys: frozenset[str], reported: bool) -> None:
    config = {"audit": {"ksd": {"enabled": True}}}
    issues = get_validator_registry().validate(config, strategy_keys=keys)
    assert any(name == "ksd_audit_requires_generative_prior" for name, _ in issues) is reported
