"""The strategy fact: what ``get_strategy_class`` decides from, and the class it picks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

__all__ = ["StrategyFact", "strategy_fact"]


@dataclass(frozen=True)
class StrategyFact:
    """What ``get_strategy_class`` decides from: the two names and where each resolves."""

    strategy_class: str | None
    training_mode: str | None
    in_table: frozenset[str]
    table_imports: frozenset[str]
    plugins: frozenset[str]
    plugin_imports: frozenset[str]
    importable_paths: frozenset[str]
    agree: bool
    resolved: str | None
    sources: tuple[str, ...] = (
        "TrainingStrategyFactory.STRATEGY_CLASS_PATHS",
        "strategy_factory._load_plugin_strategy_paths",
        "TrainingStrategyFactory.get_strategy_class",
        "TrainingStrategyFactory._refuse_a_second_class",
    )


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _imports(dotted: str) -> bool:
    module, _, attr = dotted.rpartition(".")
    if not module:
        return False
    try:
        return hasattr(importlib.import_module(module), attr)
    except ImportError:
        return False


def strategy_fact(settings: Any) -> tuple[StrategyFact, type | None]:
    """The strategy fact and the class it resolves to (``None`` when it resolves to none).

    The class is returned so every other fact is read against this one resolution.
    """
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training import strategy_factory as sf

    table = sf.TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    training = getattr(settings, "training", None)
    sc = _name(getattr(training, "strategy_class", None))
    tm = _name(getattr(training, "training_mode", None))
    names = [n for n in (sc, tm) if n]
    plugins = sf._load_plugin_strategy_paths()
    factory = sf.TrainingStrategyFactory()
    try:
        cls = factory.get_strategy_class(settings)
    except ConfigurationError:
        cls = None
    agree = False
    if sc and tm:
        try:
            alone = SimpleNamespace(strategy_class=sc, training_mode=None)
            factory._refuse_a_second_class(
                factory.get_strategy_class(SimpleNamespace(training=alone)), sc, tm
            )
            agree = True
        except ConfigurationError:
            agree = False
    fact = StrategyFact(
        strategy_class=sc,
        training_mode=tm,
        in_table=frozenset(n for n in names if n in table),
        table_imports=frozenset(n for n in names if n in table and _imports(table[n])),
        plugins=frozenset(n for n in names if n in plugins),
        plugin_imports=frozenset(n for n in names if n in plugins and _imports(plugins[n])),
        importable_paths=frozenset(n for n in names if "." in n and _imports(n)),
        agree=agree,
        resolved=None if cls is None else f"{cls.__module__}.{cls.__qualname__}",
    )
    return fact, cls
