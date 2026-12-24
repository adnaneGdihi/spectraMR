"""Resolve the kwargs of each child node a generator declares, through the one resolver.

A parent's constructor cannot resolve SSOT injections itself (it holds no config), so
``resolve_generator_kwargs`` resolves each child as a generator of its own: the same steps,
gated by the child's own constructor contract (DC, ``num_timesteps``, device, ...). The
result, with the top-level ``model.*`` fields the child's constructor can take on a swept
slot (a ``**kwargs`` child takes them all, as it did through its parent), is written into
the node's ``params`` and ``build_child`` builds from it. A node the slot rejects is left as
authored: the judge and the builder report it.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

from spectramr.config.schemas.child_node import child_node
from spectramr.models.child_registries import CHILD_REGISTRIES
from spectramr.models.child_slots import child_default, child_node_findings, child_slots
from spectramr.models.registry import MODEL_REGISTRY

__all__ = ["resolve_child_nodes"]


def _with(obj: Any, **update: Any) -> Any:
    """``obj`` with ``update`` applied: a pydantic copy, or a copy of a duck-typed stand-in."""
    if hasattr(obj, "model_copy"):
        return obj.model_copy(update=update)
    clone = copy.copy(obj) if not isinstance(obj, SimpleNamespace) else SimpleNamespace(**vars(obj))
    for name, value in update.items():
        setattr(clone, name, value)
    return clone


def _takes(schema: Any, key: str) -> bool:
    """Whether the child's constructor takes ``key``: it names it, or swallows into ``**kwargs``."""
    return not schema.owner or schema.accepts_var_kwargs or schema.declares(key)


def resolve_child_nodes(
    config: Any,
    model_cls: type | None,
    model_type: str | None,
    kwargs: dict[str, Any],
    *,
    device: Any = None,
) -> None:
    """Replace each child slot of ``kwargs`` by its node with the child's resolved ``params``."""
    if model_cls is None and model_type in MODEL_REGISTRY:
        model_cls = MODEL_REGISTRY[model_type]["class"]
    if model_cls is None:  # an unregistered model is the registry checks' finding
        return
    from spectramr.infrastructure.builders.generator_kwargs import (
        resolve_full_generator_kwargs,
        resolve_generator_kwargs,
    )

    for slot, spec in child_slots(model_cls).items():
        value = kwargs.get(slot)
        if value is None:
            value = child_default(model_cls, slot)
        if value is None or child_node_findings(model_cls, slot, value) or spec.role != "generator":
            continue
        node = child_node(value, path=f"model.model_kwargs.{slot}")
        schema = CHILD_REGISTRIES[spec.registry].schema(node.type)
        # The parent's warm start belongs to the parent, not to its child.
        view = _with(
            config,
            model=_with(
                config.model,
                model_type=node.type,
                model_kwargs=dict(node.params),
                warm_start=None,
            ),
        )
        if spec.swept:
            params = resolve_full_generator_kwargs(
                view, model_cls=schema.cls, model_type=node.type, device=device
            ).kwargs
        else:
            params = resolve_generator_kwargs(
                view, model_cls=schema.cls, model_type=node.type, device=device
            )
        kwargs[slot] = {
            "type": node.type,
            "params": {
                k: v
                for k, v in params.items()
                if k not in spec.forced and (k in node.params or _takes(schema, k))
            },
        }
