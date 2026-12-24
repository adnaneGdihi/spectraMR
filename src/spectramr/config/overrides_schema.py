"""Schema lookups behind the override parser, split from :mod:`spectramr.config.overrides`."""

from __future__ import annotations

import types
import typing
from typing import Any

from pydantic import BaseModel


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    """The Pydantic model classes an annotation names, through Optional/Union/Annotated."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    if typing.get_origin(annotation) is typing.Annotated:
        return _models_in(typing.get_args(annotation)[0])
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return [m for arg in typing.get_args(annotation) for m in _models_in(arg)]
    return []


def _destination_rejects_none(keys: list[str]) -> bool:
    """Whether the schema field at ``keys`` refuses ``None`` but accepts ``'none'``.

    ``False`` whenever the path cannot be resolved to one schema field (a dict-typed
    subtree, an unknown key), which keeps the historical ``none`` → ``None`` parse.
    """
    from pydantic import TypeAdapter, ValidationError

    from spectramr.config.settings import TrainingSettings

    models: list[type[BaseModel]] = [TrainingSettings]
    field = None
    for i, key in enumerate(keys):
        field = next((m.model_fields[key] for m in models if key in m.model_fields), None)
        if field is None:
            return False
        if i < len(keys) - 1:
            models = _models_in(field.annotation)
    if field is None or _models_in(field.annotation):
        return False
    adapter: TypeAdapter[Any] = TypeAdapter(field.annotation)
    try:
        adapter.validate_python(None)
        return False
    except ValidationError:
        pass
    try:
        adapter.validate_python("none")
    except ValidationError:
        return False
    return True
