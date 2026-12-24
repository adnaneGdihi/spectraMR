"""The load-time judge and snapshot lift of ``model.discriminator_component.kwargs``.

A discriminator takes its child nodes (the sense-bridge critic) the same way a generator does,
so a node it would refuse, a legacy flat spelling the table moved into one and a parameter
the table renamed are judged here by the rules the generator side uses
(``child_node_findings``, ``MODEL_KWARG_RELOCATIONS``).
``judge_model_kwargs`` appends these judgements under the ``discriminator_component.kwargs.``
prefix, so the build and the audit refuse them at the sites that already refuse a misplaced key.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from spectramr.infrastructure.builders.child_node_judge import judge_child_nodes
from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind
from spectramr.infrastructure.builders.model_kwarg_child_lift import (
    complete_child_types,
    lift_scoped_key,
    scoped_message,
)
from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    relocation_for,
    targets,
)

__all__ = ["DISC_PREFIX", "judge_discriminator_kwargs", "lift_discriminator_kwargs"]

#: Dotted prefix of every judgement of a discriminator's kwargs.
DISC_PREFIX = "discriminator_component.kwargs."


def _component(model: Any) -> tuple[str, dict[str, Any]] | None:
    comp = getattr(model, "discriminator_component", None)
    if comp is None or not getattr(comp, "name", ""):
        return None
    return str(comp.name), dict(comp.kwargs or {})


def judge_discriminator_kwargs(settings: Any) -> dict[str, Any]:
    """``{DISC_PREFIX + key: Judgement}`` for each legacy key and each defective node."""
    from spectramr.infrastructure.builders.model_kwarg_relocations import Judgement, KwargClass

    found = _component(settings.model)
    if found is None:
        return {}
    name, kwargs = found
    out: dict[str, Any] = {}
    for key, value in kwargs.items():
        rec = relocation_for(key, name, value)
        if rec is None or rec.kind not in ("child", "renamed"):
            continue
        root = "model.discriminator_component.kwargs"
        message = scoped_message(key, rec, name, root=root)
        fate = Fate(FateKind.REFUSED, ", ".join(targets(rec)), rec.reason)
        out[DISC_PREFIX + key] = Judgement(KwargClass.REFUSED, fate, message, True, name)
    for key, judgement in judge_child_nodes(name, kwargs).items():
        out.setdefault(DISC_PREFIX + key, judgement)
    return out


def lift_discriminator_kwargs(
    declared: dict[str, Any], settings: Any, misplaced: Mapping[str, str], path: Any
) -> dict[str, Any]:
    """``declared`` with the legacy flat keys among ``misplaced`` lifted to the discriminator's nodes.

    Raises:
        ValueError: With its own message, for a misplaced key that is a node's defect rather
            than a legacy spelling.
    """
    from spectramr.models.registry import get_model_class

    if not misplaced:
        return declared
    name, kwargs = _component(settings.model) or ("", {})
    legacy = {}
    for full, message in misplaced.items():
        key = full.removeprefix(DISC_PREFIX)
        rec = None if "." in key else relocation_for(key, name, kwargs.get(key))
        if rec is None or rec.kind not in ("child", "renamed"):
            raise ValueError(f"{path}: {message}")
        legacy[key] = rec
    out = copy.deepcopy(declared)
    kept = out["model"]["discriminator_component"]["kwargs"]
    touched: set[str] = set()
    for key, rec in sorted(legacy.items()):
        slots, _ = lift_scoped_key(kept, key, kept.pop(key), rec, path=path)
        touched |= slots
    complete_child_types(kept, touched, get_model_class(name), path=path)
    return out
