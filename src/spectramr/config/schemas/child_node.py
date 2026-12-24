"""The ``{type, params}`` node a parent model takes in place of a flat bag of child kwargs.

A parent that wraps a child (a mean network, a kernel network) declares one slot per child
and takes a :class:`ChildNode` for it. The rules about what a node may hold live with the
registries, in ``models/child_slots.py``; this module is only the shape, so ``config`` and
every layer above can read it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

__all__ = [
    "DEFAULT_BACKBONE_TYPE",
    "MIGRATED_BACKBONES",
    "ChildNode",
    "backbone_scope",
    "child_node",
    "child_params",
    "child_type",
]


class ChildNode(BaseModel):
    """One child of a parent model: a registered ``type`` and the ``params`` it is built with."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    type: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


def child_node(value: object, *, path: str) -> ChildNode:
    """A :class:`ChildNode` from a node or a ``{type, params}`` mapping.

    Raises:
        ValueError: Naming ``path`` when ``value`` is neither.
    """
    if isinstance(value, ChildNode):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be {{type, params}}, got {type(value).__name__}: {value!r}")
    try:
        return ChildNode.model_validate(dict(value))
    except ValidationError as exc:
        raise ValueError(f"{path} must be {{type, params}}: {exc}") from exc


#: The backbone a k-space cold-diffusion arm builds when it declares none.
DEFAULT_BACKBONE_TYPE = "unet"

#: The backbone types whose family declares ``backbone: {type, params}``.
MIGRATED_BACKBONES: frozenset[str] = frozenset(
    {
        "hat",
        "dit",
        "uvit",
        "diffit",
        "kspace_former",
        "kspace_ar",
        "kspace_masked",
        "score_mri",
        "diff_varnet",
        "diff_varnet_kan",
        "e2e_varnet",
        "modl",
        "classical_sense",
        "sense_combined_unet",
        "reference_guided_unet",
        "vision_transformer",
        "swin_transformer",
        "swinir",
        "restormer",
        "swin_diff_rec",
        "swin_diff_rec_kan",
        "nafnet",
        "vision_mamba",
        "complex_unet",
        "unet",
    }
)


def child_type(model_kwargs: Mapping[str, Any], slot: str, default: str) -> str:
    """``model_kwargs[slot].type``, or ``default`` when the slot is not declared as a node.

    A flat ``backbone_type`` is not read: authored YAML is refused by the judge, and a run
    snapshot is lifted into the node before anything resolves it.
    """
    declared = model_kwargs.get(slot)
    # Another model's legacy ``backbone`` (a name, a flat mapping) is not a node.
    is_node = isinstance(declared, ChildNode) or (
        isinstance(declared, Mapping) and "type" in declared and set(declared) <= {"type", "params"}
    )
    if declared is None or (slot == "backbone" and not is_node):
        return default
    return child_node(declared, path=f"model.model_kwargs.{slot}").type


def child_params(model_kwargs: Mapping[str, Any], slot: str) -> dict[str, Any]:
    """``model_kwargs[slot].params`` as a plain dict; empty when the slot is not declared."""
    value = model_kwargs.get(slot)
    if value is None:
        return {}
    return dict(child_node(value, path=f"model.model_kwargs.{slot}").params)


def backbone_scope(model_kwargs: Mapping[str, Any]) -> str | None:
    """The ``backbone_type`` a relocation record is scoped against, or None for a model with none.

    A ``backbone`` that is not a node (an alias model's legacy spelling) is not a backbone scope.
    """
    try:
        return child_type(model_kwargs, "backbone", DEFAULT_BACKBONE_TYPE)
    except ValueError:
        return None
