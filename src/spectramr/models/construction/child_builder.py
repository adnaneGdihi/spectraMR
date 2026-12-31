"""Build the child a parent's ``{type, params}`` slot names: the one construction site of a child.

A parent calls :func:`build_child` from its own constructor, because the widths it forces on
the child are functions of the parent's own parameters. The node is checked against the
slot by ``child_node_defects`` first, the same rules the load-time judge applied.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from spectramr.config.schemas.child_node import ChildNode, child_node
from spectramr.models.child_registries import CHILD_REGISTRIES
from spectramr.models.child_slots import child_node_defects, child_slots

__all__ = ["build_child"]

logger = logging.getLogger(__name__)


def build_child(
    owner: type,
    slot: str,
    node: ChildNode | Mapping[str, Any],
    *,
    forced: Mapping[str, Any] = MappingProxyType({}),
    defaults: Mapping[str, Any] = MappingProxyType({}),
) -> Any:
    """Validate ``node`` against ``owner``'s ``slot`` and build it with ``{**defaults, **params, **forced}``.

    Raises:
        TypeError: When ``slot`` is not declared, or ``forced`` / ``defaults`` name a key the
            slot does not list (the parent's code is wrong).
        ValueError: With every defect of the node, joined by `` | ``.
    """
    spec = child_slots(owner).get(slot)
    if spec is None:
        raise TypeError(f"{owner.__name__} declares no child slot {slot!r}")
    if not set(forced) <= spec.forced or not set(defaults) <= spec.defaulted:
        raise TypeError(
            f"{owner.__name__}.{slot}: forced {sorted(set(forced) - spec.forced)} and defaulted "
            f"{sorted(set(defaults) - spec.defaulted)} are not listed on the slot."
        )
    node = child_node(node, path=f"{owner.__name__}.{slot}")
    if defects := child_node_defects(owner, slot, node):
        raise ValueError(" | ".join(defects))
    kwargs = {**defaults, **node.params, **forced}
    logger.info("[child] %s.%s: building %s %s", owner.__name__, slot, spec.registry, node.type)
    return CHILD_REGISTRIES[spec.registry].build(node.type, kwargs, role=spec.role)
