"""The child records are scoped, child-kind, and name registered model_types."""

from __future__ import annotations

from spectramr.infrastructure.builders.model_kwarg_child_records import CHILD_ENTRIES, KERNEL
from spectramr.infrastructure.builders.model_kwarg_relocation_record import REST_KEY, Relocation
from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    MODEL_KWARG_RELOCATIONS,
    validate_relocation_scopes,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import MODEL_REGISTRY


def _records() -> list[tuple[str, Relocation]]:
    return [
        (key, rec)
        for key, recs in CHILD_ENTRIES.items()
        for rec in ((recs,) if isinstance(recs, Relocation) else recs)
    ]


def test_every_child_entry_is_a_scoped_child_record() -> None:
    assert _records()
    assert all(rec.kind == "child" and rec.models for _, rec in _records())


def test_the_child_entries_are_in_the_table_and_name_registered_models() -> None:
    populate_model_registry()
    assert all(key in MODEL_KWARG_RELOCATIONS for key in CHILD_ENTRIES)
    validate_relocation_scopes(
        {k: MODEL_KWARG_RELOCATIONS[k] for k in CHILD_ENTRIES}, set(MODEL_REGISTRY)
    )


def test_the_remainder_record_is_keyed_by_the_star_and_scoped_to_the_wrapper_models() -> None:
    recs = [r for k, r in _records() if k == REST_KEY]
    assert all("{key}" in r.canonical[0] for r in recs)
    assert {m for r in recs for m in r.models} >= {"loupe", "uncertainty_wrapper"}
    assert not {m for r in recs for m in r.models} & set(KERNEL)
