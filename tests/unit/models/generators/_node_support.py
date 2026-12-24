"""Test support: build a migrated backbone from the flat kwargs a test already spells.

A migrated family takes ``backbone: {type, params}``; a test that sets up a build context
with flat ``{"depth": 2, ...}`` kwargs is translated through the same frozen map the relocation
records come from, so the test and the lift cannot disagree about a rename.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.backbone_family_moves import FAMILY_MOVES
from spectramr.models.generators.backbone_builders import BackboneBuildContext, build_backbone


def node_params(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The ``backbone.params`` a flat ``kwargs`` of backbone ``name`` becomes."""
    moves = next((m for names, m in FAMILY_MOVES.items() if name in names), {})
    prefix = "backbone.params."
    return {
        moves[k].removeprefix(prefix): v
        for k, v in kwargs.items()
        if k in moves and moves[k].startswith(prefix)
    }


def build_flat(name: str, built: BackboneBuildContext | tuple[BackboneBuildContext, dict], **extra: Any):
    """``build_backbone`` for ``name``; ``built`` is a context or a ``(context, flat kwargs)`` pair."""
    ctx, flat = built if isinstance(built, tuple) else (built, {})
    return build_backbone(name, ctx, node_params(name, {**flat, **extra}))


def to_node(kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` with ``backbone_type`` and a migrated family's flat keys moved into ``backbone``."""
    name = kwargs.get("backbone_type")
    if name is None:
        return dict(kwargs)
    moves = next((m for names, m in FAMILY_MOVES.items() if name in names), {})
    rest = {k: v for k, v in kwargs.items() if k not in moves}
    return {**rest, "backbone": {"type": name, "params": node_params(name, kwargs)}}
