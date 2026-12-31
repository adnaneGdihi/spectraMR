"""``SolverItemsDataset``: the data, arrays and references of one item, as its record names them.

Every file is read by ``spectramr_io`` through ``data.readers``. The values are served as stored, in
single precision: a solver reads physical units, so nothing is scaled, cropped or reordered.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from spectramr.data.index.solver_items_record import (
    ARRAY_KEY,
    ITEM_KEY,
    REFERENCE_KEY,
    VALID_KEY,
)
from spectramr.data.readers import read
from spectramr.data.splits.split_guard import file_records

__all__ = ["SolverItemsDataset"]


def _single(array: Any) -> torch.Tensor:
    value = torch.as_tensor(array)
    return value.to(torch.complex64 if value.is_complex() else torch.float32)


class SolverItemsDataset(torch.utils.data.Dataset):
    """Plain dicts: ``input`` (the data), ``target`` (the first of ``score``), one
    ``solver_array_<name>`` per array and one ``solver_reference_<name>`` per scored reference."""

    def __init__(self, records: list[dict[str, Any]], score: list[str]) -> None:
        self.records = list(records)
        self.score = list(score)
        if not self.score:
            raise ValueError("solver_items: data.solver_items.score names no reference to score.")
        for record in self.records:
            if missing := sorted(set(self.score) - set(record["solver_item"].references)):
                raise ValueError(
                    f"{record['primary_path']}: data.solver_items.score names {missing}; the item "
                    f"has the references {sorted(record['solver_item'].references)}."
                )

    @property
    def digest(self) -> str:
        """blake2b-256 of what the records state and which files they name."""
        state = hashlib.blake2b(digest_size=32)
        for record in self.records:
            keys = ("manifest_id", "solver_item", "item_values")
            state.update(repr([record[k] for k in keys]).encode())
        return state.hexdigest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard."""
        return file_records(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        item, files = record["solver_item"], record["item_paths"]
        data = _single(read(record["primary_path"]).array)
        path = record["primary_path"]
        if data.ndim != len(item.axes):
            raise ValueError(f"{path}: {tuple(data.shape)} data, and its record names {item.axes}.")
        _check_holds(path, data, item.holds)
        out = {"input": data, "file_id": record["file_id"], "subject_id": record["subject_id"]}
        out[ITEM_KEY] = item.dumps()
        for name in item.arrays:
            values = record["item_values"].get(name)
            out[ARRAY_KEY + name] = _single(
                read(files[f"arrays/{name}"]).array if values is None else values
            )
        for name, holds in item.array_holds.items():
            _check_holds(f"{path}: array {name}", out[ARRAY_KEY + name], holds)
        for name in self.score:
            out[REFERENCE_KEY + name] = _single(read(files[f"references/{name}"]).array)
        out["target"] = out[REFERENCE_KEY + self.score[0]]
        if item.has_valid:
            out[VALID_KEY] = _single(read(files["valid"]).array)
        return out


def _check_holds(what: str, data: torch.Tensor, holds: str) -> None:
    """Raise when the numbers are not what the record says they are."""
    if data.is_complex() != (holds == "complex"):
        raise ValueError(f"{what}: {data.dtype} numbers, and the record says {holds!r}.")
    if holds == "magnitude" and bool((data < 0).any()):
        raise ValueError(f"{what}: negative numbers, and the record says 'magnitude'.")
    if holds == "complex" and not bool(data.imag.any()) and not bool((data.real < 0).any()):
        raise ValueError(
            f"{what}: complex numbers without an imaginary part or a sign are magnitudes: say so."
        )
