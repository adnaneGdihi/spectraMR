"""The ``"renamed"`` records of ``MODEL_KWARG_RELOCATIONS``, one module per rename family.

A family module sets ``SINCE``, ``REASON`` and ``RENAMES``, a tuple of ``(old, new, model_types)``:
the model_types whose constructor renamed ``old`` to ``new``. The relocation table merges
:data:`RENAME_ENTRIES` in, so a family lands as one new module and touches no shared list.
"""

from __future__ import annotations

import importlib
import pkgutil

from spectramr.infrastructure.builders.model_kwarg_relocation_record import Relocation

__all__ = ["RENAME_ENTRIES"]


def _collect() -> dict[str, tuple[Relocation, ...]]:
    records: dict[str, list[Relocation]] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        family = importlib.import_module(f"{__name__}.{info.name}")
        for old, new, models in family.RENAMES:
            records.setdefault(old, []).append(
                Relocation(new, "renamed", family.SINCE, family.REASON, tuple(models))
            )
    return {key: tuple(recs) for key, recs in records.items()}


#: ``{legacy model_kwargs key: its scoped renamed records}``; one record per family and key.
RENAME_ENTRIES: dict[str, tuple[Relocation, ...]] = _collect()
