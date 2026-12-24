"""The class table behind ``test_base_class_table_golden``: what every strategy class declares and which class owns each hook."""

from __future__ import annotations

import dataclasses
import enum
import importlib
from types import SimpleNamespace
from typing import Any

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

OWNED_HOOKS = ("train_step", "validation_step", "_generate_predictions", "_compute_losses_impl")
CONFIG = SimpleNamespace(model=SimpleNamespace(model_type="unet"))


def _render(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "type": type(value).__name__,
            **{f.name: _render(getattr(value, f.name)) for f in dataclasses.fields(value)},
        }
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, type):
        return f"<class {value.__name__}>"
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_render(v) for v in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, dict):
        return {str(k): _render(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _attempt(fn: Any) -> Any:
    try:
        return _render(fn())
    except Exception as exc:  # recorded, not hidden: an error is part of the table
        return f"ERROR {type(exc).__name__}"


def declared_classvars() -> list[str]:
    own = vars(BaseTrainingStrategy).get("__annotations__", {})
    return sorted(n for n, h in own.items() if "ClassVar" in str(h))


def strategy_classes() -> dict[str, type]:
    found: dict[str, type] = {}
    for path in TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values():
        module, _, name = path.rpartition(".")
        cls = getattr(importlib.import_module(module), name)
        found[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return dict(sorted(found.items()))


def owner_of(cls: type, name: str) -> str | None:
    owner = next((k for k in cls.__mro__ if name in k.__dict__), None)
    return owner.__qualname__ if owner else None


def row(cls: type, classvars: list[str]) -> dict[str, Any]:
    host = object.__new__(cls)
    base_values = {n: _attempt(lambda n=n: getattr(BaseTrainingStrategy, n)) for n in classvars}
    values = {n: _attempt(lambda n=n: getattr(cls, n)) for n in classvars}
    out: dict[str, Any] = {
        "classvars_differing_from_base": {n: v for n, v in values.items() if v != base_values[n]},
        "owners": {n: owner_of(cls, n) for n in OWNED_HOOKS},
        "applies_declared_target_chain": _attempt(host.applies_declared_target_chain),
        "applies_declared_input_chain": _attempt(host.applies_declared_input_chain),
        "validation_applies_declared_chains": _attempt(host.validation_applies_declared_chains),
        "applies_declared_post_model": _attempt(host.applies_declared_post_model),
        "builds_own_model_input_for": _attempt(lambda: cls.builds_own_model_input_for(CONFIG)),
        "reaches_base_width_guard": _attempt(cls.reaches_base_width_guard),
        "target_width_guard_deferral": _attempt(lambda: cls.target_width_guard_deferral(CONFIG)),
        "validation_emits_rung_keys_only": _attempt(
            lambda: cls.validation_emits_rung_keys_only(CONFIG)
        ),
        "converts_loader_target": _attempt(lambda: cls.converts_loader_target(CONFIG)),
        "resolve_inference_family": _attempt(lambda: cls.resolve_inference_family(CONFIG)),
        "resolve_paradigm": _attempt(lambda: cls.resolve_paradigm(CONFIG)),
        "resolve_inference_requirement": _attempt(
            lambda: cls.resolve_inference_requirement(CONFIG)
        ),
        "standalone_infer_blocker": _attempt(lambda: cls.standalone_infer_blocker(CONFIG)),
        "held_out_level_blocker": {
            str(k): _attempt(lambda k=k: cls.held_out_level_blocker(CONFIG, k))
            for k in HeldOutLevelKind
        },
    }
    return out


def class_table() -> dict[str, Any]:
    classvars = declared_classvars()
    return {
        "base_mro": [c.__name__ for c in BaseTrainingStrategy.__mro__],
        "base_members": sorted(n for n in vars(BaseTrainingStrategy) if not n.startswith("__")),
        "classvars": classvars,
        "base_classvars": {
            n: _attempt(lambda n=n: getattr(BaseTrainingStrategy, n)) for n in classvars
        },
        "classes": {name: row(cls, classvars) for name, cls in strategy_classes().items()},
    }
