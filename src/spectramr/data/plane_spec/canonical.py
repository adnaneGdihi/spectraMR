"""The canonical value form of a plan, and its bytes.

``plain`` reduces a value to JSON data: ``None``, ``bool``, ``int``, finite ``float``, ``str``,
tuples (arrays) and ``str``-keyed dicts. Enums become their value, sets sorted tuples, paths
POSIX strings, dataclasses and pydantic models dicts of their fields. Anything else raises.

``dumps`` writes the one canonical text: UTF-8 JSON, ``sort_keys``, separators ``,`` and ``:``,
``ensure_ascii``, no NaN or infinity. Floats print as Python's shortest round-trip ``repr``
(``1.0`` stays ``1.0``, ``1`` stays ``1``); tuples and lists are both arrays. ``loads`` returns
arrays as tuples so a decoded plan equals the plan that was encoded; whether bytes are canonical
is Rust's decision (``plane_spec_digest``), made before ``loads`` runs.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Set
from enum import Enum
from pathlib import PurePath
from typing import Any

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.shared.utils.path_normalizer import PathNormalizer


def _refuse(path: str, what: str) -> PlaneRefused:
    return PlaneRefused("spec", "value", path, what)


def plain(value: Any, path: str = "$") -> Any:
    """``value`` as canonical JSON data; ``path`` names it in a refusal."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return plain(value.value, path)
    if isinstance(value, int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _refuse(path, f"non-finite float {value!r} has no canonical form")
        return value
    if isinstance(value, PurePath):
        return value.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: plain(getattr(value, f.name), f"{path}.{f.name}")
            for f in dataclasses.fields(value)
        }
    if hasattr(value, "model_dump") and hasattr(type(value), "model_fields"):
        fields = type(value).model_fields
        return {name: plain(getattr(value, name), f"{path}.{name}") for name in fields}
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _refuse(path, f"mapping key {key!r} is a {type(key).__name__}, not a str")
            out[key] = plain(item, f"{path}.{key}")
        return out
    if isinstance(value, Set):
        items = [plain(item, f"{path}[]") for item in value]
        return tuple(sorted(items, key=dumps_text))
    if isinstance(value, tuple | list):
        return tuple(plain(item, f"{path}[{i}]") for i, item in enumerate(value))
    raise _refuse(path, f"a {type(value).__name__} has no canonical form")


#: ``data`` fields that choose a model or operator, not a plane input: the plane's transforms run
#: ``kernels::nufft`` whatever ``nufft_backend`` names, so the field never enters the plan.
OPERATOR_CHOICES = frozenset({"nufft_backend"})


#: Chain facts a declared step is checked against. A step that reads one carries it in its kwargs.
CHECKED_FACTS = frozenset({"served_contrasts", "reads_measurement", "repetition_time_s"})


def plain_plan(value: Any, path: str) -> Any:
    """``plain`` of a block or kwargs without its operator choices and its checked facts."""
    skip = OPERATOR_CHOICES | CHECKED_FACTS
    return {k: v for k, v in plain(value, path).items() if k not in skip}


def declared_data(data: Any, exclude: Set[str]) -> dict[str, Any]:
    """The plain ``data`` block without the ``exclude`` fields, with ``source.root`` as declared
    plus a token for its base, so the digest does not depend on the checkout."""
    skip = exclude | OPERATOR_CHOICES
    declared = plain({n: getattr(data, n) for n in type(data).model_fields if n not in skip}, "data")
    if "source" in declared:
        root, base = PathNormalizer.declared_form(data.source.root)
        declared["source"] = {**declared["source"], "root": root, "root_base": base}
    return declared


def dumps_text(value: Any) -> str:
    """The canonical text of already-plain ``value``; no ``default=``, so a stray type raises."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def dumps(value: Any) -> bytes:
    """The canonical bytes of already-plain ``value``."""
    return dumps_text(value).encode("ascii")


def _tuples(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuples(item) for item in value)
    if isinstance(value, dict):
        return {key: _tuples(item) for key, item in value.items()}
    return value


def loads(data: bytes) -> Any:
    """Decode bytes Rust has accepted as canonical; arrays come back as tuples."""
    return _tuples(json.loads(bytes(data).decode("ascii")))
