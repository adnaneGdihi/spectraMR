"""The load-time judge of child nodes: dotted-key judgements from ``child_node_findings``.

``judge_model_kwargs`` appends these to the flat keys' judgements, so a node the builder
would refuse is refused at the same two call sites (``ModelBuilder.build_generator`` and the
audit probe). A defect is :func:`spectramr.models.child_slots.child_node_findings`; the
declared params of a node that fits are classified from the child's constructor schema alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.child_node import child_node
from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind
from spectramr.infrastructure.builders.model_kwarg_relocations import Judgement, KwargClass
from spectramr.models.child_registries import CHILD_REGISTRIES
from spectramr.models.child_slots import child_node_findings, child_slots
from spectramr.models.constructor_schema import Declaration, read_schema

__all__ = ["judge_child_nodes"]


def _refused(owner: str, slot: str, message: str) -> Judgement:
    return Judgement(
        KwargClass.REFUSED, Fate(FateKind.REFUSED, f"{owner}.{slot}", message), message, True, owner
    )


def judge_child_nodes(
    model_type: str, model_kwargs: Mapping[str, Any], prefix: str = ""
) -> dict[str, Judgement]:
    """``{"<slot>" | "<slot>.type" | "<slot>.params.<key>": Judgement}`` for every declared node.

    A defect is REFUSED and misplaced; a param the child declares is DECLARED, one a child
    with ``**kwargs`` swallows is SWALLOWED. Recurses into the slots of each child.
    """
    from spectramr.models.registry import get_model_class

    try:
        owner_cls = get_model_class(model_type)
    except ValueError:  # an unregistered model is the registry checks' finding
        return {}
    out: dict[str, Judgement] = {}
    for slot, spec in child_slots(owner_cls).items():
        value = model_kwargs.get(slot)
        if value is None:
            continue
        findings = child_node_findings(owner_cls, slot, value, label=model_type)
        for finding in findings:
            out[f"{prefix}{finding.key}"] = _refused(model_type, slot, finding.message)
        if findings:
            continue
        node = child_node(value, path=f"model.model_kwargs.{slot}")
        schema = CHILD_REGISTRIES[spec.registry].schema(node.type)
        if prefix:  # the top-level slot key is judged by the flat path: the constructor names it
            out[f"{prefix}{slot}"] = Judgement(
                KwargClass.DECLARED, Fate(FateKind.DELIVERED), owner=model_type
            )
        for key in sorted(node.params):
            swallowed = read_schema(schema, key) is Declaration.SWALLOWED
            kind = KwargClass.SWALLOWED if swallowed else KwargClass.DECLARED
            fate = Fate(FateKind.DELIVERED, node.type)
            out[f"{prefix}{slot}.params.{key}"] = Judgement(kind, fate, owner=node.type)
        out |= judge_child_nodes(node.type, node.params, prefix=f"{prefix}{slot}.params.")
    return out
