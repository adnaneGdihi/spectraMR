"""Options added after the first evaluation digests: a field so marked in its schema is in a
digest, and in a run's record, only where it is not at its default. ``late_entries`` does the same for
entries added to a table."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

__all__ = ["LATE", "RECEPTION", "SEQUENCE", "changed", "drop_options_left_off", "options_set", "stated"]

#: ``json_schema_extra`` of a field added after digests existed.
LATE: dict[str, Any] = {"late_option": True}
#: A late protocol option that brings its scan to a measured one.
RECEPTION: dict[str, Any] = LATE | {"reception": True}
#: A late protocol option of the written sequence.
SEQUENCE: dict[str, Any] = LATE | {"sequence": True}


def _left_off(model: BaseModel, name: str) -> bool:
    default = type(model).model_fields[name].get_default(call_default_factory=True)
    return getattr(model, name) == default


def changed(model: BaseModel, names: Iterable[str]) -> list[str]:
    """Those of the options ``names`` of ``model`` that are not at their default."""
    return [name for name in names if not _left_off(model, name)]


def drop_options_left_off(model: BaseModel, state: dict[str, Any]) -> None:
    """Deletes from ``state``, the dump of ``model``, every late option left off, at any depth."""
    for name, field in type(model).model_fields.items():
        value, extra = getattr(model, name), field.json_schema_extra or {}
        if extra.get("late_option") and _left_off(model, name):
            del state[name]
        elif name in state:  # an excluded field is in no dump
            _drop_inside(value, state[name])
            for key, default in extra.get("late_entries", {}).items():
                if state[name].get(key) == default:
                    del state[name][key]


def _drop_inside(value: Any, state: Any) -> None:
    if isinstance(value, BaseModel):
        drop_options_left_off(value, state)
    elif isinstance(value, (dict, list, tuple)):
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            # A dump writes the key of a mapping as text.
            _drop_inside(item, state[str(key)] if isinstance(value, dict) else state[key])


def stated(model: BaseModel) -> dict[str, Any]:
    """``model`` as a digest or a record reads it: an option left off is not in it, so adding the
    option to the schema changed neither."""
    state = model.model_dump(mode="json")
    drop_options_left_off(model, state)
    return state


def options_set(model: BaseModel, mark: str) -> dict[str, Any]:
    """``{name: value as a record reads it}`` of the fields of ``model`` marked ``mark`` and not left at
    their default."""
    fields = type(model).model_fields
    return {
        name: value
        for name, value in stated(model).items()
        if (fields[name].json_schema_extra or {}).get(mark) and not _left_off(model, name)
    }
