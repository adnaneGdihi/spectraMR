"""The strategy fact records both names, where each resolves, and the class picked."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.validation.plan_facts.strategy import strategy_fact


def test_a_dotted_path_resolves_by_import_not_the_table(ssdu_settings) -> None:
    fact, cls = strategy_fact(ssdu_settings)
    assert cls is not None
    assert fact.strategy_class in fact.importable_paths
    assert fact.strategy_class == fact.resolved


def test_an_unknown_strategy_resolves_to_nothing() -> None:
    training = SimpleNamespace(strategy_class="no_such_strategy_anywhere", training_mode=None)
    fact, cls = strategy_fact(SimpleNamespace(training=training))
    assert cls is None and fact.resolved is None and not fact.in_table


def _training(sc: str | None, tm: str | None) -> SimpleNamespace:
    return SimpleNamespace(training=SimpleNamespace(strategy_class=sc, training_mode=tm))


def test_a_training_mode_naming_the_same_class_agrees() -> None:
    fact, cls = strategy_fact(_training("ssdu", "ssdu"))
    assert fact.agree and cls is not None


def test_a_training_mode_naming_another_class_disagrees() -> None:
    fact, cls = strategy_fact(_training("ssdu", "gan"))
    assert not fact.agree and cls is None


def test_a_lone_strategy_class_has_nothing_to_agree_with() -> None:
    fact, _ = strategy_fact(_training("ssdu", None))
    assert not fact.agree and fact.plugin_imports == frozenset()
