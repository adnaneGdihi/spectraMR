"""Lift a flat ``model_kwargs`` key of a run snapshot into the child nodes that own it now.

The ``"child"`` records of ``MODEL_KWARG_RELOCATIONS`` name the targets (``<slot>.type`` or
``<slot>.params.<name>``, or the bare ``<slot>`` for a flat mapping). A key with several
targets is written to each: the old constructor forwarded one bag to every child, so the
fan-out reproduces what ran. A target already declared with another value raises, because
the snapshot cannot say which one the run used. A node left without a ``type`` takes the
constructor's default node's type.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    MODEL_KWARG_RELOCATIONS,
    Relocation,
    targets,
)

__all__ = [
    "complete_child_types",
    "lift_base_diffusion_field",
    "lift_child_key",
    "lift_denoising_field",
    "lift_flat_backbone_type",
    "lift_scoped_key",
    "scoped_message",
]


def _declare(
    holder: dict[str, Any], name: str, value: Any, *, key: str, path: Any, where: str
) -> None:
    if name in holder and holder[name] != value:
        raise ValueError(
            f"{path}: model.model_kwargs.{key}={value!r} disagrees with {where}={holder[name]!r}; "
            "the snapshot cannot say which one the run used."
        )
    holder[name] = copy.deepcopy(value)


_NO_TOP: Mapping[str, Any] = MappingProxyType({})

#: A flat child mapping's legacy channel spellings and the names they carry now.
_CHANNELS = {"input_channels": "in_channels", "output_channels": "out_channels"}


def reshape_flat(value: Any, *, key: str, top: Mapping[str, Any], path: Any) -> dict[str, Any]:
    """The ``{type, params}`` node of a legacy ``{type | model_type, **flat}`` mapping.

    The channel spellings are renamed, and an inner channel count equal to the top-level one
    is dropped: the slot defaults it to exactly that. A mapping naming no type gets the
    constructor's default node's type from ``complete_child_types``.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: model.model_kwargs.{key} must be a mapping, got {value!r}.")
    flat: dict[str, Any] = {}
    for k, v in value.items():
        if k in ("type", "model_type"):
            continue
        name = _CHANNELS.get(k, k)
        if name in flat:
            raise ValueError(f"{path}: model.model_kwargs.{key} spells {name!r} twice.")
        flat[name] = v
    names = {value[k] for k in ("type", "model_type") if k in value}
    if len(names) > 1:
        raise ValueError(
            f"{path}: model.model_kwargs.{key} names two types, {sorted(map(str, names))}."
        )
    params = {k: v for k, v in flat.items() if not (k in top and top[k] == v)}
    node = {"type": names.pop()} if names else {}  # a missing type takes the default node's
    return {**node, "params": params} if params else node


def lift_child_key(
    kept: dict[str, Any],
    key: str,
    value: Any,
    rec: Relocation,
    *,
    path: Any,
    top: Mapping[str, Any] = _NO_TOP,
) -> set[str]:
    """Write ``value`` to every target of ``rec`` in ``kept``; the slots touched."""
    slots: set[str] = set()
    for target in targets(rec):
        slot, _, rest = target.partition(".")
        if not rest:
            reshaped = reshape_flat(value, key=key, top=top, path=path)
            if slot in kept and kept[slot] != reshaped:
                raise ValueError(
                    f"{path}: model.model_kwargs.{key} and model.model_kwargs.{slot} are one "
                    "node; the snapshot cannot say which one the run used."
                )
            kept[slot] = reshaped
            slots.add(slot)
            continue
        node = kept.setdefault(slot, {})
        if not isinstance(node, dict):
            raise ValueError(
                f"{path}: model.model_kwargs.{slot} is not a node; cannot lift {key!r}."
            )
        slots.add(slot)
        if rest == "type":
            _declare(node, "type", value, key=key, path=path, where=f"{slot}.type")
            continue
        name = rest.removeprefix("params.").replace("{key}", key)
        holder = node.setdefault("params", {})
        if name != "*":
            _declare(holder, name, value, key=key, path=path, where=f"{slot}.params.{name}")
            continue
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: model.model_kwargs.{key} must be a mapping, got {value!r}.")
        for inner, item in value.items():
            _declare(
                holder, inner, item, key=f"{key}.{inner}", path=path, where=f"{slot}.params.{inner}"
            )
    return slots


def scoped_message(
    key: str, rec: Relocation, model_type: str, root: str = "model.model_kwargs"
) -> str:
    """The refusal of a scoped key: a rename of the constructor's, or a move into child nodes."""
    if rec.kind == "renamed":
        return (
            f"{root}.{key} was renamed {rec.canonical} for model_type "
            f"{model_type!r} on {rec.since} ({rec.reason}); declare {rec.canonical}."
        )
    into = " and ".join(t.replace("{key}", key) for t in targets(rec))
    return (
        f"{root}.{key} moved into {into} on {rec.since} (child node; "
        f"{rec.reason}); declare it there."
    )


def lift_scoped_key(
    kept: dict[str, Any],
    key: str,
    value: Any,
    rec: Relocation,
    *,
    path: Any,
    top: Mapping[str, Any] = _NO_TOP,
) -> tuple[set[str], str]:
    """Lift a renamed or child key in ``kept``; the child slots touched and the log text."""
    if rec.kind == "child":
        slots = lift_child_key(kept, key, value, rec, path=path, top=top)
        into = ", ".join(t.replace("{key}", key) for t in targets(rec))
        return slots, f"`{key}` -> `{into}` (child node {rec.since})"
    name = str(rec.canonical)
    if name in kept and kept[name] != value:
        raise ValueError(
            f"{path}: model.model_kwargs.{key}={value!r} disagrees with {name}={kept[name]!r}; "
            "the snapshot cannot say which one the run used."
        )
    kept[name] = value
    return set(), f"`{key}` -> `{name}` (renamed {rec.since})"


def complete_child_types(
    kept: dict[str, Any], slots: set[str], model_cls: type, *, path: Any
) -> None:
    """Give each lifted node without a ``type`` the type of the constructor's default node."""
    from spectramr.models.child_slots import child_default

    for slot in sorted(slots):
        node = kept[slot]
        if node.get("type"):
            continue
        default = child_default(model_cls, slot)
        if default is None:
            raise ValueError(
                f"{path}: model.model_kwargs.{slot} has params but no type, and "
                f"{model_cls.__name__} has no default {slot} node."
            )
        node["type"] = default.type


def lift_denoising_field(declared: dict[str, Any], path: Any) -> dict[str, Any]:
    """Move a snapshot's retired ``model.denoising_model`` into ``model.model_kwargs``.

    The field left the model schema when the wrappers took their denoiser as a child node;
    the relocation table then reshapes the flat mapping it carries. Both spellings declared
    raise, because the snapshot cannot say which one the run used.
    """
    model = declared.get("model")
    if not isinstance(model, dict) or "denoising_model" not in model:
        return declared
    out = copy.deepcopy(declared)
    value = out["model"].pop("denoising_model")
    kwargs = out["model"].setdefault("model_kwargs", {})
    if "denoising_model" in kwargs and kwargs["denoising_model"] != value:
        raise ValueError(
            f"{path}: model.denoising_model and model.model_kwargs.denoising_model are both "
            "declared; the snapshot cannot say which one the run used."
        )
    kwargs["denoising_model"] = value
    return out


def lift_flat_backbone_type(declared: dict[str, Any], path: Any) -> dict[str, Any]:
    """Move a snapshot's flat ``model_kwargs.backbone_type`` into the ``backbone`` node's type.

    Authored YAML never comes through here: the judge refuses it. A snapshot must be lifted before
    it is validated, because nothing reads the flat key any more and the backbone would resolve
    to the default; the family's other flat knobs are then lifted into ``backbone.params`` by the
    relocation table. A node declared with another type raises, because the snapshot cannot say
    which one the run used.
    """
    model = declared.get("model")
    kwargs = model.get("model_kwargs") if isinstance(model, dict) else None
    models = {m for rec in MODEL_KWARG_RELOCATIONS.get("backbone_type", ()) for m in rec.models}
    if not isinstance(kwargs, dict) or "backbone_type" not in kwargs:
        return declared
    if model.get("model_type") not in models:
        return declared
    out = copy.deepcopy(declared)
    kept = out["model"]["model_kwargs"]
    flat = kept.pop("backbone_type")
    node = kept.get("backbone")
    if node is None:
        kept["backbone"] = {"type": flat}
    elif not (isinstance(node, Mapping) and node.get("type") == flat):
        raise ValueError(
            f"{path}: model.model_kwargs.backbone_type={flat!r} and model.model_kwargs.backbone="
            f"{node!r} are both declared; the snapshot cannot say which one the run used."
        )
    return out


_INNER_CHANNELS = {"inner_in_channels": "in_channels", "inner_out_channels": "out_channels"}


def lift_base_diffusion_field(declared: dict[str, Any], path: Any) -> dict[str, Any]:
    """Move a snapshot's retired ``model.base_diffusion_config`` into ``model_kwargs.base``.

    ``{base_model_type, base_model_kwargs}`` becomes the ``{type, params}`` node (the old
    handler's default type is kept when none is named, and ``inner_in/out_channels`` take the
    ``in_channels``/``out_channels`` names). A ``base`` already declared with another value
    raises, because the snapshot cannot say which one the run used.
    """
    model = declared.get("model")
    if not isinstance(model, dict) or "base_diffusion_config" not in model:
        return declared
    out = copy.deepcopy(declared)
    config = out["model"].pop("base_diffusion_config") or {}
    params = {
        _INNER_CHANNELS.get(k, k): v for k, v in dict(config.get("base_model_kwargs") or {}).items()
    }
    node: dict[str, Any] = {"type": config.get("base_model_type", "conditional_diffusion_generator")}
    if params:
        node["params"] = params
    kwargs = out["model"].setdefault("model_kwargs", {})
    if "base" in kwargs and kwargs["base"] != node:
        raise ValueError(
            f"{path}: model.base_diffusion_config and model.model_kwargs.base are both "
            "declared; the snapshot cannot say which one the run used."
        )
    kwargs["base"] = node
    return out
