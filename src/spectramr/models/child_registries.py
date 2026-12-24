"""The registries a child node's ``type`` resolves through, behind one small protocol.

A slot (``models/child_slots.py``) names its registry by key. ``model`` is the model
registry: a generator is built by the model factory, a discriminator by its own primitive,
so a child goes through the same constructor route a top-level model does. ``forward_process``
is the cold-diffusion forward processes, each with a pydantic params model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from spectramr.models.constructor_schema import (
    ConstructorSchema,
    model_constructor_schema,
    params_model_schema,
)

__all__ = ["CHILD_REGISTRIES", "ChildRegistry"]


class ChildRegistry(Protocol):
    """What a slot needs of the registry its child type is looked up in."""

    name: str

    def names(self) -> tuple[str, ...]:
        """Every registered type, sorted."""

    def role_of(self, type_: str) -> str:
        """The role the type registers under (``"generator"`` or ``"discriminator"``)."""

    def schema(self, type_: str) -> ConstructorSchema:
        """The constructor schema of ``type_``; raises ``ValueError`` when unregistered."""

    def build(self, type_: str, kwargs: Mapping[str, Any], *, role: str) -> Any:
        """The child module for ``type_`` built with ``kwargs``."""


class _ModelRegistry:
    """``model``: the registered models, built as the model factory builds a top-level one."""

    name = "model"

    def names(self) -> tuple[str, ...]:
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        return tuple(sorted(MODEL_REGISTRY))

    def role_of(self, type_: str) -> str:
        from spectramr.models.registry import MODEL_REGISTRY

        return str(MODEL_REGISTRY[type_]["role"])

    def schema(self, type_: str) -> ConstructorSchema:
        self.names()
        return model_constructor_schema(type_)

    def build(self, type_: str, kwargs: Mapping[str, Any], *, role: str) -> Any:
        from spectramr.models.factories.model_factory import get_model_factory

        factory = get_model_factory()
        if role == "discriminator":
            return factory.create_discriminator(type_, **kwargs)
        return factory.create_generator(type_, **kwargs)


class _ForwardProcessRegistry:
    """``forward_process``: the cold-diffusion forward processes, each with a params model."""

    name = "forward process"

    def names(self) -> tuple[str, ...]:
        from spectramr.models.diffusion.forward_process_registry import list_forward_processes

        return tuple(list_forward_processes())

    def role_of(self, type_: str) -> str:
        return "generator"

    def schema(self, type_: str) -> ConstructorSchema:
        from spectramr.models.diffusion.forward_process_registry import process_params_model

        return params_model_schema(type_, process_params_model(type_))

    def build(self, type_: str, kwargs: Mapping[str, Any], *, role: str) -> Any:
        """Validate the declared params, then build with them and the parent's forced keys."""
        from spectramr.models.diffusion.forward_process_registry import (
            build_forward_process,
            process_params_model,
        )

        model = process_params_model(type_)
        declared = {k: v for k, v in kwargs.items() if k in model.model_fields}
        forced = {k: v for k, v in kwargs.items() if k not in model.model_fields}
        params = model.model_validate(declared).model_dump(exclude_unset=True)
        return build_forward_process(type_, **forced, **params)


class _BackboneRegistry:
    """``backbone``: the migrated k-space backbones, each with a params model."""

    name = "backbone"

    def names(self) -> tuple[str, ...]:
        from spectramr.models.generators import backbone_builders

        return tuple(sorted(backbone_builders.BACKBONE_PARAMS))

    def role_of(self, type_: str) -> str:
        return "generator"

    def schema(self, type_: str) -> ConstructorSchema:
        from spectramr.models.generators.backbone_builders import backbone_params_model

        self.names()
        model = backbone_params_model(type_)
        if model is None:
            raise ValueError(f"backbone {type_!r} takes no params node; it is not migrated.")
        return params_model_schema(type_, model)

    def build(self, type_: str, kwargs: Mapping[str, Any], *, role: str) -> Any:
        """Split the merged mapping: the bridge's context fields, and the node's params."""
        from spectramr.models.generators.backbone_builders import (
            BackboneBuildContext,
            build_backbone,
        )
        from spectramr.models.generators.backbone_slot import CONTEXT_FIELDS

        context = {k: v for k, v in kwargs.items() if k in CONTEXT_FIELDS}
        params = {k: v for k, v in kwargs.items() if k not in CONTEXT_FIELDS}
        return build_backbone(type_, BackboneBuildContext(**context), params)


CHILD_REGISTRIES: dict[str, ChildRegistry] = {
    "model": _ModelRegistry(),
    "forward_process": _ForwardProcessRegistry(),
    "backbone": _BackboneRegistry(),
}
