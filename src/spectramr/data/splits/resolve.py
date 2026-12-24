"""The one entry point that partitions an index into train / val / test (data SSOT).

The shuffle, the group arithmetic and every refusal live in ``spectramr_io.split_records``; this
module only turns an item index into the string columns the crate reads and maps its indices back.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

from spectramr.data.splits.split_utils import (
    normalise_identities,
    normalise_identity,
    record_split_key,
)

__all__ = [
    "identity_column",
    "normalise_identity",
    "split_by_strategy",
    "split_indices",
    "subject_column",
]


def identity_column[T](
    records: Sequence[T], key: Callable[[T], Hashable] = record_split_key
) -> list[str]:
    """The crate's ``subject_id`` column: each record's split identity, normalised."""
    return normalise_identities(key(r) for r in records)


def subject_column(records: Sequence[Mapping[str, Any]], source: str) -> list[str]:
    """The crate's ``subject_id`` column of manifest-v1 records: each record's own ``subject_id``.

    Subject identity has one owner, the v1 ``subject_id`` column; the crate's ``naming`` rule only
    cross-checks it against file names. The crate refuses a manifest row without one when it reads the file, so this raises only on records
    that did not come from a manifest.

    Raises:
        ValueError: a record carries no ``subject_id``; the message names ``source`` and the
            record's index in ``records``.
    """
    out = []
    for i, r in enumerate(records):
        sid = r.get("subject_id")
        if not sid:
            name = r.get("relative_path") or r.get("primary_path") or r.get("file_id")
            raise ValueError(
                f"{source}: record {i} ({name!r}) carries no subject_id. Subject identity is the "
                "manifest v1 subject_id column; write the records with spectramr_io "
                "(tools/manifest/regenerate_manifests.py) so every row carries one."
            )
        out.append(sid)
    return normalise_identities(out)


def split_indices(
    columns: dict, strategy: dict, seed: int, select: dict | None = None, *, naming: str
):
    """The crate's answer: ``(train, val, test, selected)``, index arrays then subjects.

    ``naming`` is the crate's rule for reading a patient off a file column
    (``declared_subjects.naming_for``). The crate's fifth item, its provenance dict, is not
    consumed here.
    """
    from spectramr_io import split_records

    train, val, test, selected, _provenance = split_records(
        columns, strategy, seed, select, naming=naming
    )
    return train, val, test, selected


def split_by_strategy[T](
    records: Sequence[T],
    columns: dict,
    strategy: dict,
    seed: int,
    select: dict | None = None,
    *,
    naming: str,
) -> tuple[list[T], list[T], list[T], list[str]]:
    """:func:`split_indices` mapped back onto ``records``; ``selected`` is the few-shot draw."""
    train, val, test, selected = split_indices(columns, strategy, seed, select, naming=naming)
    return (
        [records[i] for i in train],
        [records[i] for i in val],
        [records[i] for i in test],
        list(selected),
    )
