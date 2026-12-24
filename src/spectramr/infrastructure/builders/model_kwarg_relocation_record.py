"""The shape of one ``MODEL_KWARG_RELOCATIONS`` record, and the accessors every reader shares."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

__all__ = ["REST_KEY", "Relocation", "binds", "is_node", "targets"]


class Relocation(NamedTuple):
    """Where one retired ``model_kwargs`` key lives now.

    Attributes:
        canonical: The owning path: the field an SSOT copy duplicates, or a moved key's home.
            A ``"child"`` record names one path per target under ``model.model_kwargs``:
            ``<slot>.type`` (the value becomes the node's type), ``<slot>.params.<name>``,
            ``<slot>.params.*`` (the value is a dict spread into params) or
            ``<slot>.params.{key}`` (the key itself is the param; for the ``"*"`` record) or
            ``<slot>`` (a legacy ``{type | model_type, **flat}`` mapping is reshaped).
        kind: ``"ssot-copy"`` (dropped when equal to ``canonical``), ``"moved"`` (lifted),
            ``"renamed"`` (``canonical`` is the new ``model_kwargs`` key; needs ``models``) or
            ``"child"`` (lifted into every target; needs ``models``) or ``"unbuilt"`` (a key
            naming a layer the model has none of; ``canonical`` is what the width or attention is
            declared through instead; needs ``models``).
        since: The date the key left ``model_kwargs``.
        reason: Why it is not a constructor argument.
        models: The model_types the record binds; empty means every model_type.
        backbones: The ``backbone_type`` values the record binds, for a model that dispatches on
            one; empty means every backbone. A backbone scope needs ``models``.
        when: The legacy key is also the name of the new slot, whose node is a mapping:
            ``"scalar"`` binds only a value that is not a mapping, ``"flat"`` only a mapping
            that is not already a node.
    """

    canonical: str | tuple[str, ...]
    kind: Literal["ssot-copy", "moved", "renamed", "child", "unbuilt"]
    since: str
    reason: str
    models: tuple[str, ...] = ()
    when: Literal["", "scalar", "flat"] = ""
    backbones: tuple[str, ...] = ()


def targets(rec: Relocation) -> tuple[str, ...]:
    """Every path ``rec`` sends its key to; the one formatter of ``canonical``."""
    return (rec.canonical,) if isinstance(rec.canonical, str) else rec.canonical


#: The record key of a flat bag: it binds every key the constructor does not name.
REST_KEY = "*"


def is_node(value: Any) -> bool:
    """Whether ``value`` is already the ``{type, params}`` shape of a child node."""
    return isinstance(value, Mapping) and "type" in value and set(value) <= {"type", "params"}


def binds(rec: Relocation, value: Any) -> bool:
    """Whether ``rec`` binds ``value`` (every value, for a record without ``when``)."""
    if rec.when == "scalar":
        return not isinstance(value, Mapping)
    return rec.when != "flat" or (isinstance(value, Mapping) and not is_node(value))
