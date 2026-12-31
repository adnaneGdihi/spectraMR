"""The slots a parent model declares for its children, and the one rule set for a node in one.

A parent names each child slot in a ``child_slots`` class attribute. :func:`child_node_findings`
is the only place that decides whether a ``{type, params}`` node fits its slot: the load-time
judge (``infrastructure/builders/child_node_judge.py``) and :func:`build_child
<spectramr.models.construction.child_builder.build_child>` both call it, so a node refused at
load is the node refused at build and the two cannot drift.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple

from spectramr.config.schemas.child_node import ChildNode, child_node
from spectramr.models.child_registries import CHILD_REGISTRIES

__all__ = [
    "ChildSlot",
    "Finding",
    "child_default",
    "child_node_defects",
    "child_node_findings",
    "child_slots",
]


@dataclass(frozen=True, slots=True)
class ChildSlot:
    """What a parent allows in one child slot.

    Attributes:
        registry: Key of ``CHILD_REGISTRIES`` the node's ``type`` resolves through.
        role: The role the child type must be registered under.
        forced: Parameters the parent supplies; ``params`` may not declare them.
        defaulted: Parameters the parent supplies unless ``params`` declares them.
        types: The admitted types; ``None`` admits every registered type of the role.
        capability: A model-registry capability the type must declare.
        swept: Whether the child also takes the parent's top-level ``model.*`` fields it names
            (the parent forwarded them through its ``**kwargs``); ``False`` for a child that
            only ever got its own declared params.
    """

    registry: str = "model"
    role: Literal["generator", "discriminator"] = "generator"
    forced: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()
    types: frozenset[str] | None = None
    capability: str | None = None
    swept: bool = True


class Finding(NamedTuple):
    """One defect of a node: the dotted key it sits at (relative to the slot) and the message."""

    key: str
    message: str


def child_slots(cls: type) -> Mapping[str, ChildSlot]:
    """``cls.child_slots``, or ``{}`` for a class that wraps no child."""
    return getattr(cls, "child_slots", None) or {}


def child_default(cls: type, slot: str) -> ChildNode | None:
    """The node ``cls.__init__`` defaults ``slot`` to; ``None`` when the slot is required or optional."""
    default = inspect.signature(cls.__init__).parameters[slot].default
    if default is inspect.Parameter.empty or default is None:
        return None
    return child_node(default, path=f"{cls.__name__}.{slot} default")


def _label(owner: type) -> str:
    from spectramr.models.registry import MODEL_REGISTRY

    return next((n for n, e in MODEL_REGISTRY.items() if e["class"] is owner), owner.__name__)


def _required(cls: type) -> set[str]:
    skipped = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return {
        n
        for n, p in inspect.signature(cls.__init__).parameters.items()
        if n != "self" and p.default is inspect.Parameter.empty and p.kind not in skipped
    }


def child_node_findings(owner: type, slot: str, node: object, *, label: str = "") -> list[Finding]:
    """Every defect of ``node`` in ``owner``'s ``slot``; empty when it builds.

    Raises:
        TypeError: When ``owner`` declares no such slot (the parent's code is wrong).
    """
    spec = child_slots(owner).get(slot)
    if spec is None:
        raise TypeError(f"{owner.__name__} declares no child slot {slot!r}")
    where = f"{label or _label(owner)}.{slot}"
    try:
        parsed = child_node(node, path=f"model.model_kwargs.{slot}")
    except ValueError as exc:
        return [Finding(slot, str(exc))]
    registry = CHILD_REGISTRIES.get(spec.registry)
    if registry is None:
        return [
            Finding(
                slot,
                f"{where}: slot names an unknown child registry {spec.registry!r}; "
                f"known: {sorted(CHILD_REGISTRIES)}.",
            )
        ]
    names = registry.names()
    if parsed.type not in names:
        near = difflib.get_close_matches(parsed.type, names, n=5)
        return [
            Finding(
                f"{slot}.type",
                f"{where}: type {parsed.type!r} is not a registered "
                f"{registry.name}. Closest of {len(names)}: {near}.",
            )
        ]
    out: list[Finding] = []
    if registry.role_of(parsed.type) != spec.role:
        out.append(
            Finding(
                f"{slot}.type",
                f"{where}: type {parsed.type!r} is registered as a "
                f"{registry.role_of(parsed.type)}, the slot takes a {spec.role}.",
            )
        )
    if spec.types is not None and parsed.type not in spec.types:
        out.append(
            Finding(
                f"{slot}.type",
                f"{where}: type {parsed.type!r} is not admitted; admitted: {sorted(spec.types)}.",
            )
        )
    if spec.capability:
        from spectramr.models.registry_capability_queries import model_supports

        if not model_supports(parsed.type, spec.capability):
            out.append(
                Finding(
                    f"{slot}.type",
                    f"{where}: type {parsed.type!r} does not declare {spec.capability}.",
                )
            )
    schema = registry.schema(parsed.type)
    for key in sorted(parsed.params):
        if key in spec.forced:
            out.append(
                Finding(
                    f"{slot}.params.{key}",
                    f"{where}.params.{key} is set by the parent (forced); remove it.",
                )
            )
        elif schema.strict and not schema.declares(key):
            out.append(
                Finding(
                    f"{slot}.params.{key}",
                    f"{where}.params.{key}: {schema.cls.__name__} "
                    f"declares no parameter {key!r}; accepted: "
                    f"{sorted(schema.params)}.",
                )
            )
    missing = sorted(_required(schema.cls) - set(parsed.params) - spec.forced - spec.defaulted)
    if missing:
        out.append(
            Finding(
                f"{slot}.params",
                f"{where}: {schema.cls.__name__} requires {missing}; declare them under params.",
            )
        )
    for inner, inner_spec in child_slots(schema.cls).items():
        if parsed.params.get(inner) is not None and inner_spec:
            out += [
                Finding(f"{slot}.params.{f.key}", f.message)
                for f in child_node_findings(
                    schema.cls, inner, parsed.params[inner], label=f"{where}.params"
                )
            ]
    return out


def child_node_defects(owner: type, slot: str, node: object) -> list[str]:
    """Every defect of ``node`` in ``owner``'s ``slot`` as a message; the one owner of the rules."""
    return [f.message for f in child_node_findings(owner, slot, node)]
