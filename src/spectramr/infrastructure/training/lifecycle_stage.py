"""SPEC-LIFECYCLE-001 X1: the lifecycle stage a strategy serves for a config.

Cost class of both functions: host-side, once per run; a strategy-table lookup and one attribute read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.strategy_factory import declared_strategy_class
from spectramr.models.capabilities import StrategyCapabilities


def resolve_lifecycle_stage(cls: type, config: object) -> LifecycleStage | None:
    """The stage of strategy ``cls`` for ``config``; ``None`` means the class declares none.

    A class that serves several stages defines a ``resolve_lifecycle_stage(config)`` classmethod
    (as ``resolve_paradigm`` does); an unknown value it returns raises.
    """
    hook = getattr(cls, "resolve_lifecycle_stage", None)
    if callable(hook):
        stage = hook(config)
    else:
        caps = getattr(cls, "capabilities", None)
        stage = caps.lifecycle_stage if isinstance(caps, StrategyCapabilities) else None
    return None if stage is None else LifecycleStage(stage)


def lifecycle_stage_of(config: Any) -> LifecycleStage | None:
    """The stage the strategy ``config`` names resolves to, or ``None`` when it names none.

    An unknown strategy name raises (``declared_strategy_class``); an unannotated class gives ``None``.
    """
    strategy_cls = declared_strategy_class(config)
    return None if strategy_cls is None else resolve_lifecycle_stage(strategy_cls, config)


def declares_parent(config: Any, *, checkpoint_from: object = None) -> bool:
    """Whether an arm names the checkpoint it continues from: the one definition of "declares a parent".

    A campaign arm declares it with ``checkpoint_from`` (injected as ``model.checkpoint_path`` when
    the job starts); a standalone arm sets ``model.checkpoint_path``. Host-side, a dict lookup.
    """
    if checkpoint_from:
        return True
    model = config.get("model") if isinstance(config, Mapping) else getattr(config, "model", None)
    path = model.get("checkpoint_path") if isinstance(model, Mapping) else getattr(model, "checkpoint_path", None)
    return isinstance(path, str) and bool(path.strip())
