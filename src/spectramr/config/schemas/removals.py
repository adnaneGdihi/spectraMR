"""Config keys removed outright: nothing replaces them.

:mod:`renames` owns keys that MOVED: every record names a canonical path, and
the fixer can carry the value there. A removed key is a different fact. Its
value never reached any code, so carrying it anywhere would change what a run
does. ``training.num_workers: 8`` moved to ``data.loader.num_workers`` would
give a run that ran on one worker eight. The only correct migration is deletion.

Most records are keys nothing ever read. A few (``was_read=True``) are knobs that
WERE read and are retired because the behaviour they switched no longer exists;
their refusal says so rather than claim the key was inert. Deletion is still the
only migration, because no code reads the value any more.

Each record names, where one exists, the key that actually governs the behaviour
the removed one advertised (``live``), so the refusal tells the author where the
setting they wanted lives without moving their value there.

The refusal is served by the same mounts as a ``raise`` rename:
:func:`renames.reject_renamed_keys` includes this table, so a block that mounts
it refuses both kinds, and :func:`rename_mounts.audit_mounts` counts these
records when it checks that every retired key has a mount. Most blocks are
``extra="ignore"`` or ``"allow"``, where a deleted field is silently dropped or
kept as an untyped extra; the refusal is what makes the deletion loud.

Every record here was drained from every loadable config before it landed
(#568, #563, #557, #306, #698, #1135, #1555).
"""


from __future__ import annotations

import copy
from typing import Any

from .removals_record import RemovalRecord
from .removals_records_core import RECORDS as _CORE
from .removals_records_data_physics import RECORDS as _DATA_PHYSICS
from .removals_records_training import RECORDS as _TRAINING

_RECORDS = [*_CORE, *_DATA_PHYSICS, *_TRAINING]


def _index(records: list[RemovalRecord]) -> dict[str, RemovalRecord]:
    out: dict[str, RemovalRecord] = {}
    for rec in records:
        if rec.legacy in out:
            raise ValueError(f"duplicate removal record for {rec.legacy!r}")
        out[rec.legacy] = rec
    return out


#: Dotted legacy path -> record.
REMOVALS: dict[str, RemovalRecord] = _index(_RECORDS)


def removals_for_block(
    block: str, table: dict[str, RemovalRecord] | None = None
) -> dict[str, RemovalRecord]:
    """Leaf name -> record, for every removal whose validator is mounted on ``block``."""
    src = REMOVALS if table is None else table
    return {rec.legacy_key: rec for rec in src.values() if rec.mount_path == block}


def strip_removed_keys(
    doc: dict[str, Any], table: dict[str, RemovalRecord] | None = None
) -> tuple[dict[str, Any], list[RemovalRecord]]:
    """A copy of ``doc`` without any removed key, and the records of the keys it dropped.

    For a run's own snapshot only, never for an authored config: a snapshot written
    before a removal still carries the key, and since no current code reads it (a
    ``was_read`` knob's behaviour is gone too), dropping it rebuilds what this
    version of the code would run. An authored config keeps the refusal, which is what
    tells its author to delete the key.
    """
    src = REMOVALS if table is None else table
    out = copy.deepcopy(doc)
    dropped: list[RemovalRecord] = []
    for rec in src.values():
        *parents, leaf = rec.legacy.split(".")
        node: Any = out
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and leaf in node:
            del node[leaf]
            dropped.append(rec)
    return out, dropped


__all__ = ["REMOVALS", "RemovalRecord", "removals_for_block", "strip_removed_keys"]
