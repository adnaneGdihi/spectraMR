"""The record of one ``solver_items`` item: which file holds what, in which unit.

An item is a manifest v1 record whose ``path`` is its data, ``NAME.npy``; ``NAME.json`` beside it is
the record this module reads and writes. Paths in it start from its own folder::

    {"solver_item": 1, "simulated": true,
     "data": {"domain": "image", "axes": ["diffusion_encoding", "row", "column"], "unit": "a.u.",
              "holds": "magnitude"},
     "arrays": {"b_values": {"values": [0, 1000], "unit": "s/mm^2"},
                "directions": {"file": "directions.npy", "unit": ""}},
     "references": {"md": {"file": "md.npy", "unit": "mm^2/s"}},
     "valid": "brain.npy",
     "parameters": {"tr": 15.0}}

``domain`` is ``image``, ``kspace`` or ``coil_images``, and ``axes`` names every axis of the data in
the file's order. ``holds`` says what the numbers are: ``magnitude``, ``signed`` (real, the sign
measured) or ``complex``; an array may state it too. ``references`` may take one
component of an output: ``{"output": "parameters", "select": [-3, 0]}`` is index 0 of its axis -3.
``valid`` marks the voxels the references hold for, and ``parameters`` the values the data were
acquired or simulated with, which a solver parameter of the same name must repeat.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.plane.writers.service import WRITER

__all__ = [
    "ARRAY_KEY",
    "DOMAINS",
    "HOLDS",
    "ITEM_KEY",
    "REFERENCE_KEY",
    "VALID_KEY",
    "Reference",
    "SolverItem",
    "read_item",
    "record_path",
    "repeats",
    "write_item",
]

#: From the least a number can say of the signal to the most.
HOLDS = ("magnitude", "signed", "complex")
DOMAINS = ("image", "kspace", "coil_images")
#: Batch keys: the item's own text, the voxels its references hold for, and the prefixes of an
#: array's and a reference's name.
ITEM_KEY = "solver_item"
VALID_KEY = "solver_item_valid"
ARRAY_KEY = "solver_array_"
REFERENCE_KEY = "solver_reference_"
_VERSION = 1
_KEYS = {"solver_item", "simulated", "data", "arrays", "references"}
_OPTIONAL = {"valid", "parameters", "image_shape"}


@dataclass(frozen=True)
class Reference:
    """What an output is scored against; ``select`` is ``(axis, index)`` of a component."""

    unit: str
    output: str
    select: tuple[int, int] | None = None


@dataclass(frozen=True)
class SolverItem:
    """What an item states of its files, without the files."""

    simulated: bool
    domain: str
    axes: tuple[str, ...]
    unit: str
    holds: str
    #: Array -> its unit, or one unit per column.
    arrays: Mapping[str, str | tuple[str, ...]]
    references: Mapping[str, Reference]
    has_valid: bool = False
    parameters: Mapping[str, Any] = field(default_factory=dict)
    image_shape: tuple[int, int] | None = None
    #: What the numbers of an array are, for the arrays that state it.
    array_holds: Mapping[str, str] = field(default_factory=dict)

    def dumps(self) -> str:
        """The item as the text a batch carries."""
        return json.dumps(asdict(self))

    @classmethod
    def loads(cls, text: str) -> SolverItem:
        """The item of :meth:`dumps`."""
        raw: dict[str, Any] = json.loads(text)
        for key, value in raw["references"].items():
            select = value["select"]
            raw["references"][key] = Reference(
                value["unit"], value["output"], None if select is None else tuple(select)
            )
        arrays = {k: tuple(v) if isinstance(v, list) else v for k, v in raw["arrays"].items()}
        shape = raw["image_shape"]
        raw["arrays"], raw["axes"] = arrays, tuple(raw["axes"])
        raw["image_shape"] = None if shape is None else tuple(shape)
        return cls(**raw)


def record_path(data_path: str | Path) -> Path:
    """The record beside an item's data file."""
    return Path(data_path).with_suffix(".json")


def _block(raw: Any, needs: set[str], may: set[str], where: str) -> dict[str, Any]:
    """``raw`` with the keys ``needs`` and at most ``may`` beside them."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} is a JSON object, got {type(raw).__name__}.")
    if missing := sorted(needs - set(raw)):
        raise ValueError(f"{where} states no {missing}.")
    if unknown := sorted(set(raw) - needs - may):
        raise ValueError(f"{where} has unknown key(s) {unknown}; it takes {sorted(needs | may)}.")
    return raw


def _unit(raw: Any, where: str) -> str | tuple[str, ...]:
    many = isinstance(raw, list)
    if not (raw if many else [raw]) or not all(
        isinstance(u, str) for u in (raw if many else [raw])
    ):
        raise ValueError(f"{where}: unit is a text, or one per column, got {raw!r}.")
    return tuple(raw) if many else raw


def _select(raw: Any, where: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    if not (isinstance(raw, list) and len(raw) == 2 and all(type(v) is int for v in raw)):
        raise ValueError(f"{where}: select is [axis, index], got {raw!r}.")
    return raw[0], raw[1]


def read_item(data_path: str | Path) -> tuple[SolverItem, dict[str, str], dict[str, list[Any]]]:
    """The item of ``data_path``, its files by role (``arrays/te``, ``references/t1``, ``valid``)
    and the arrays its record writes out, by name.

    Raises:
        ValueError: when the record is missing, or a key of it is missing, unknown or malformed.
    """
    path = record_path(data_path)
    if not path.is_file():
        raise ValueError(f"solver_items: {data_path} has no record {path}.")
    where = f"solver_items record {path}"
    raw = _block(json.loads(path.read_text()), _KEYS, _OPTIONAL, where)
    if raw["solver_item"] != _VERSION:
        raise ValueError(f"{where}: solver_item is {raw['solver_item']!r}, this reads {_VERSION}.")
    if not isinstance(raw["simulated"], bool):
        raise ValueError(f"{where}: simulated is true or false, got {raw['simulated']!r}.")
    data = _block(raw["data"], {"domain", "axes", "unit", "holds"}, set(), f"{where}: data")
    axes = data["axes"]
    if not isinstance(axes, list) or not axes or len({str(a) for a in axes}) != len(axes):
        raise ValueError(f"{where}: data.axes names each axis once, got {axes!r}.")
    if data["domain"] not in DOMAINS:
        raise ValueError(f"{where}: data.domain is one of {DOMAINS}, got {data['domain']!r}.")
    if data["holds"] not in HOLDS:
        raise ValueError(f"{where}: data.holds is one of {HOLDS}, got {data['holds']!r}.")
    if not isinstance(data["unit"], str) or not data["unit"]:
        raise ValueError(f"{where}: data.unit is a text, got {data['unit']!r}.")
    files: dict[str, str] = {}
    written: dict[str, list[Any]] = {}

    def file(name: Any) -> str:
        return str(path.parent / str(name))

    arrays, holds = {}, {}
    for name, entry in _block(raw["arrays"], set(), set(raw["arrays"]), f"{where}: arrays").items():
        at = f"{where}: arrays.{name}"
        entry = _block(entry, {"unit"}, {"file", "values", "holds"}, at)
        if ("file" in entry) == ("values" in entry):
            raise ValueError(f"{at} states either a file or its values.")
        arrays[name] = _unit(entry["unit"], at)
        if (its := entry.get("holds")) is not None:
            if its not in HOLDS:
                raise ValueError(f"{at}: holds is one of {HOLDS}, got {its!r}.")
            holds[name] = its
        if "file" in entry:
            files[f"arrays/{name}"] = file(entry["file"])
        else:
            written[name] = entry["values"]
    references = {}
    named = _block(raw["references"], set(), set(raw["references"]), f"{where}: references")
    for name, entry in named.items():
        at = f"{where}: references.{name}"
        entry = _block(entry, {"file", "unit"}, {"output", "select"}, at)
        if not isinstance(entry["unit"], str):
            raise ValueError(f"{at}: unit is a text, got {entry['unit']!r}.")
        select = _select(entry.get("select"), at)
        references[name] = Reference(entry["unit"], str(entry.get("output", name)), select)
        files[f"references/{name}"] = file(entry["file"])
    if not references:
        raise ValueError(f"{where} names no reference: there is nothing to score.")
    if raw.get("valid") is not None:
        files["valid"] = file(raw["valid"])
    shape = raw.get("image_shape")
    if shape is not None and not (len(shape) == 2 and all(type(n) is int for n in shape)):
        raise ValueError(f"{where}: image_shape is [rows, columns], got {shape!r}.")
    item = SolverItem(
        raw["simulated"],
        data["domain"],
        tuple(str(a) for a in axes),
        data["unit"],
        data["holds"],
        arrays,
        references,
        "valid" in files,
        dict(raw.get("parameters") or {}),
        None if shape is None else (shape[0], shape[1]),
        holds,
    )
    return item, files, written


def write_item(
    folder: Path,
    name: str,
    data: np.ndarray,
    *,
    domain: str,
    axes: list[str],
    unit: str,
    holds: str,
    simulated: bool,
    arrays: Mapping[str, tuple[Any, ...]],
    references: Mapping[str, tuple[Any, ...]],
    valid: np.ndarray | None = None,
    parameters: Mapping[str, Any] | None = None,
    image_shape: tuple[int, int] | None = None,
) -> Path:
    """Write one item into ``folder`` and read its record back; returns its data file.

    ``arrays`` holds ``(array, unit[, holds])`` and ``references`` ``(array, unit[, output[, select]])``.
    """
    folder.mkdir(parents=True, exist_ok=True)

    def save(stem: str, value: np.ndarray) -> str:
        value = np.ascontiguousarray(value)
        single = np.complex64 if np.iscomplexobj(value) else np.float32
        WRITER.write_volume(folder / f"{stem}.npy", value.astype(single))
        return f"{stem}.npy"

    if data.ndim != len(axes):
        raise ValueError(f"solver_items: {data.shape} data with {len(axes)} axes {axes}.")
    record: dict[str, Any] = {
        "solver_item": _VERSION,
        "simulated": simulated,
        "data": {"domain": domain, "axes": axes, "unit": unit, "holds": holds},
        "arrays": {},
        "references": {},
    }
    for key, (value, its, *rest) in arrays.items():
        entry = {"file": save(f"{name}.{key}", value), "unit": its}
        record["arrays"][key] = entry | dict(zip(("holds",), rest, strict=False))
    for key, (value, its, *rest) in references.items():
        entry = {"file": save(f"{name}.reference.{key}", value), "unit": its}
        entry |= dict(zip(("output", "select"), rest, strict=False))
        record["references"][key] = entry
    if valid is not None:
        record["valid"] = save(f"{name}.valid", valid)
    if parameters:
        record["parameters"] = dict(parameters)
    if image_shape is not None:
        record["image_shape"] = list(image_shape)
    path = folder / save(name, data)
    record_path(path).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    read_item(path)
    return path


def repeats(stated: Any, used: Any) -> bool:
    """A solver parameter repeats the value the item states."""
    if isinstance(stated, bool) or not isinstance(stated, (int, float)):
        return stated == used
    return isinstance(used, (int, float)) and math.isclose(stated, used, rel_tol=1e-6)
