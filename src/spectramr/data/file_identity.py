"""The one refusal for a volume that carries no ``file_id`` (SPEC-LIFECYCLE-001 ruling 2026-11-29).

Per-volume identity (the split guard's record digest) and per-volume scoring (the OOD gate's
:class:`VolumeAssembler` slice loop) both key on ``file_id``. A missing one is never replaced by
a path stem, an index or ``"unknown"``: the error names the dataset and the offending record.
The check and its error class are ``spectramr_io``'s (``require_file_ids``), the same the split
guard raises.

Cost: host-side, one crate call per record list or slice.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from spectramr.core.native_extension import extension_for

__all__ = ["MissingFileIdError", "require_file_id", "require_file_ids"]

_IO = extension_for(
    "spectramr.data.file_identity checks file_id in spectramr_io",
    ("require_file_ids", "MissingFileIdError"),
)

#: A volume reached a per-volume consumer without a ``file_id`` (a ``ValueError``).
MissingFileIdError: type[ValueError] = _IO.MissingFileIdError


def require_file_ids(records: Iterable[Any], *, dataset: str, where: str) -> list[str]:
    """Each record's ``file_id`` as text, in order.

    A record is a mapping or an object with a ``file_id`` attribute (e.g. a TorchIO subject).
    ``where`` names the consumer ("split guard", "OOD-gate volume scoring").

    Raises:
        MissingFileIdError: A record has no ``file_id``, or an empty one; the message names
            ``dataset``, ``where`` and the record.
    """
    return list(_IO.require_file_ids(list(records), dataset=dataset, where=where))


def require_file_id(record: Any, *, dataset: str, where: str) -> str:
    """:func:`require_file_ids` of one record."""
    return require_file_ids([record], dataset=dataset, where=where)[0]
