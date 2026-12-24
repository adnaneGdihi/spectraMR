"""Planted Python mutants of the batch reader, one per route the model-input laws name.

Each maps a name to (owner, attribute, factory): the factory returns the replacement for
``owner.attribute``, which the test patches in before re-running the cases.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.coil_map_names import COIL_MAP_ALIASES
from spectramr.data import batch_types as bt

_REAL_READ = bt.read_batch_field
_REAL_FROM_DICT = bt.BatchAdapter.from_dict
_REAL_GETITEM = bt.TrainingBatch.__getitem__


def _dict_only_gate():
    """The pre-#4065 shape: isinstance(batch, dict), then getattr, which misses metadata."""

    def read(batch: Any, *names: str, default: Any = None) -> Any:
        for name in names:
            value = batch.get(name) if isinstance(batch, dict) else getattr(batch, name, None)
            if value is not None:
                return value
        return default

    return read


def _falls_to_another_key():
    """``batch.get(a) or batch.get("input")``: an absent field answers with the input."""

    def read(batch: Any, *names: str, default: Any = None) -> Any:
        value = _REAL_READ(batch, *names)
        return value if value is not None else _REAL_READ(batch, "input", default=default)

    return read


def _default_on_absence():
    """An absent field is filled with zeros instead of being reported absent."""

    def read(batch: Any, *names: str, default: Any = None) -> Any:
        value = _REAL_READ(batch, *names)
        return value if value is not None else torch.zeros(1)

    return read


def _coil_spelling_not_reconciled():
    """TrainingBatch answers only the canonical coil key; the other spellings miss."""

    def getitem(self, key):
        if isinstance(key, str) and key in COIL_MAP_ALIASES[1:]:
            raise KeyError(key)
        return _REAL_GETITEM(self, key)

    return getitem


def _dict_reads_its_own_spelling_only():
    """A plain mapping answers only the spelling it carries (the pre-reconciliation reader)."""

    def read(batch: Any, *names: str, default: Any = None) -> Any:
        if isinstance(batch, dict):
            for name in names:
                if batch.get(name) is not None:
                    return batch[name]
            return default
        return _REAL_READ(batch, *names, default=default)

    return read


def _dict_conflict_read_past():
    """A conflicting mapping still answers its non-coil fields (the pre-2026-11-22 reader)."""

    def read(batch: Any, *names: str, default: Any = None) -> Any:
        if isinstance(batch, dict):
            for name in names:
                in_family = name in COIL_MAP_ALIASES
                value = bt.resolve_coil_maps(batch) if in_family else batch.get(name)
                if value is not None:
                    return value
            return default
        return _REAL_READ(batch, *names, default=default)

    return read


def _conflicting_spellings_admitted():
    """from_dict binds the first coil spelling even when another carries different maps."""

    def from_dict(batch_data, axes=None):
        present = [k for k in COIL_MAP_ALIASES if batch_data.get(k) is not None]
        keep = {k: v for k, v in batch_data.items() if k not in present[1:]}
        return _REAL_FROM_DICT(keep, axes)

    return staticmethod(from_dict)


MUTANTS = {
    "dict_only_gate": (bt, "read_batch_field", _dict_only_gate),
    "falls_to_another_key": (bt, "read_batch_field", _falls_to_another_key),
    "default_on_absence": (bt, "read_batch_field", _default_on_absence),
    "coil_spelling_not_reconciled": (
        bt.TrainingBatch,
        "__getitem__",
        _coil_spelling_not_reconciled,
    ),
    "dict_reads_its_own_spelling_only": (
        bt,
        "read_batch_field",
        _dict_reads_its_own_spelling_only,
    ),
    "dict_conflict_read_past": (bt, "read_batch_field", _dict_conflict_read_past),
    "conflicting_spellings_admitted": (
        bt.BatchAdapter,
        "from_dict",
        _conflicting_spellings_admitted,
    ),
}


LAW_SET = "execute/batch_field_selection"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "mapping_reads_another_key": (
        "mapping_picks_the_declared_field",
        "    case True{}:\n      lookup(k, ps)",
        "    case True{}:\n      first_present(ps, ps)",
    ),
    "mapping_conflict_read_past": (
        "refused_batch_is_never_read",
        "      checked(ok, k, ps)",
        "      lookup(k, ps)",
    ),
    "mapping_coil_conflict_admitted": (
        "refused_batch_is_never_read",
        "      resolved(ok, al, ps)",
        "      first_present(al, ps)",
    ),
    "mapping_coil_spelling_looked_up": (
        "coil_spelling_agrees_across_containers",
        "      dict_read(elem(d, fam), d, ps, fam, ok)",
        "      lookup(d, ps)",
    ),
    "absence_defaults_to_the_declared_key": (
        "mapping_absent_field_is_absent",
        "    case False{}:\n      Absent{}",
        "    case False{}:\n      Picked{k}",
    ),
    "dict_only_gate": (
        "batch_picks_the_declared_field",
        "          bound(elem(d, fam), d, ps, fam)",
        "          Absent{}",
    ),
    "batch_falls_to_another_key": (
        "batch_agrees_with_its_mapping",
        "    case False{}:\n      lookup(d, ps)",
        "    case False{}:\n      first_present(ps, ps)",
    ),
    "batch_defaults_on_absence": (
        "batch_absent_field_is_absent",
        "    case False{}:\n      lookup(d, ps)",
        "    case False{}:\n      hit(True{}, d)",
    ),
    "coil_spelling_not_reconciled": (
        "coil_spelling_reads_the_bound_alias",
        "    case True{}:\n      first_present(fam, ps)",
        "    case True{}:\n      lookup(d, ps)",
    ),
    "absent_coil_maps_default": (
        "absent_coil_maps_are_absent",
        "    case True{}:\n      first_present(fam, ps)",
        "    case True{}:\n      prefer(True{}, d, first_present(fam, ps))",
    ),
    "conflicting_spellings_admitted": (
        "refused_batch_is_never_read",
        "        case False{}:\n          Refused{}",
        "        case False{}:\n          bound(elem(d, fam), d, ps, fam)",
    ),
}
