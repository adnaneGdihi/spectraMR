"""Checkpoint-operation registry (SPEC-LIFECYCLE-001 X3); template: ``register_tto_objective``.

The built-in operations are imported by the package ``__init__``, so any import of this module's
package sees them registered.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops.types import CheckpointOperation


@dataclass(frozen=True)
class CheckpointOpEntry:
    name: str
    cls: type[CheckpointOperation]
    stage: LifecycleStage
    config: type[BaseModel]
    report: type[BaseModel]
    loaders: tuple[str, ...]
    needs_model: bool
    required_witnesses: tuple[str, ...]


CHECKPOINT_OPS: dict[str, CheckpointOpEntry] = {}


def _is_model(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, BaseModel)


def register_checkpoint_op(
    name: str,
    *,
    stage: LifecycleStage,
    config: type[BaseModel],
    report: type[BaseModel],
    loaders: tuple[str, ...] = (),
    needs_model: bool = False,
    required_witnesses: tuple[str, ...],
) -> Callable[[type], type]:
    """Register an operation class under ``name``; duplicate name, non-enum stage or non-BaseModel raises.

    SPEC-LIFECYCLE-001 X3. Host-side once per import.
    """
    if not isinstance(stage, LifecycleStage):
        raise TypeError(f"checkpoint op {name!r}: stage must be a LifecycleStage, got {stage!r}")
    for label, model in (("config", config), ("report", report)):
        if not _is_model(model):
            raise TypeError(f"checkpoint op {name!r}: {label} must be a pydantic BaseModel subclass")
    if not required_witnesses:
        raise ValueError(f"checkpoint op {name!r} names no required witness")

    def decorate(cls: type) -> type:
        if name in CHECKPOINT_OPS:
            raise ValueError(f"checkpoint op {name!r} is already registered.")
        arity = getattr(cls, "max_sources", None)
        if arity is not None and (isinstance(arity, bool) or not isinstance(arity, int) or arity < 1):
            raise ValueError(f"checkpoint op {name!r}: max_sources must be an int >= 1, got {arity!r}")
        cls.name = name  # type: ignore[attr-defined]
        CHECKPOINT_OPS[name] = CheckpointOpEntry(
            name, cls, stage, config, report, tuple(loaders), needs_model, tuple(required_witnesses)
        )
        return cls

    return decorate


def get_checkpoint_op(name: str) -> CheckpointOpEntry:
    """The entry for ``name``; an unknown name raises listing the registered ones.

    SPEC-LIFECYCLE-001 X3. Host-side dict lookup.
    """
    try:
        return CHECKPOINT_OPS[name]
    except KeyError:
        raise KeyError(
            f"unknown checkpoint operation {name!r}; registered: {sorted(CHECKPOINT_OPS)}"
        ) from None


def entry_for_block(entry: CheckpointOpEntry, block: BaseModel) -> CheckpointOpEntry:
    """``entry`` with the loaders the block needs, for an operation that declares ``loaders_for(block)``.

    SPEC-LIFECYCLE-001 X3. Host-side, once per run.
    """
    loaders_for = getattr(entry.cls, "loaders_for", None)
    return entry if loaders_for is None else replace(entry, loaders=tuple(loaders_for(block)))
