"""The model fact: the class the factory builds and its kwarg route.

The factory's class is the one training constructs; the registry's is kept beside it
so a disagreement between the two is visible rather than resolved here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["ModelFact", "model_fact"]


@dataclass(frozen=True)
class ModelFact:
    """What ``ModelBuilder.build_generator`` builds for one arm, read from its owners.

    ``errors`` maps a field to the ``"<Type>: message"`` its owner raised, the shape the
    step-0 trace records. ``child_judgements`` holds ``(dotted_key, kind, owner, message)``
    per declared child-node key (``kernel.params.features``), observe-only.
    """

    model_type: str | None
    factory_class: str | None
    route: str | None
    registry_class: str | None
    spatial_rank: int | None
    errors: tuple[tuple[str, str], ...] = ()
    child_judgements: tuple[tuple[str, str, str, str], ...] = ()
    sources: tuple[str, ...] = (
        "ModelCreator.generator_kwargs_route",
        "models.registry.get_model_class",
        "child_node_judge.judge_child_nodes",
        "models.registry_capability_queries.resolve_model_spatial_dims",
    )

    @property
    def classes_agree(self) -> bool:
        """Whether the factory builds the class the registry names for ``model_type``."""
        return self.factory_class == self.registry_class


def _dotted(cls: type | None) -> str | None:
    return None if cls is None else f"{cls.__module__}.{cls.__qualname__}"


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def model_fact(settings: Any) -> ModelFact:
    """The model fact of one arm."""
    from spectramr.models.factories.model_factory import get_model_factory
    from spectramr.models.registry import get_model_class
    from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

    model = getattr(settings, "model", None)
    model_type = getattr(model, "model_type", None)
    errors: dict[str, str] = {}
    creator = get_model_factory().model_creator  # populates the model registry
    route, factory_cls = creator.generator_kwargs_route(model_type)
    try:
        registry_cls: type | None = get_model_class(model_type)
    except ValueError as exc:
        registry_cls, errors["registry_class"] = None, _error(exc)

    child: tuple[tuple[str, str, str, str], ...] = ()
    try:
        from spectramr.infrastructure.builders.child_node_judge import judge_child_nodes

        child = tuple(
            (key, j.kind.value, j.owner, j.message)
            for key, j in judge_child_nodes(model_type, getattr(model, "model_kwargs", None) or {}).items()
        )
    except Exception as exc:
        errors["child_judgements"] = _error(exc)

    rank: int | None = None
    try:
        rank = resolve_model_spatial_dims(model)
    except Exception as exc:
        errors["spatial_rank"] = _error(exc)

    return ModelFact(
        model_type=model_type,
        factory_class=_dotted(factory_cls),
        route=route,
        registry_class=_dotted(registry_cls),
        spatial_rank=rank,
        errors=tuple(sorted(errors.items())),
        child_judgements=child,
    )
