"""Record identity for splitting (data SSOT): which subject or file a record belongs to.

The resolver is ``spectramr_io``'s (``splits/identity.rs``): a subject field (blank once stripped
is no subject), then a BIDS ``sub-*`` label in the file name, then the patient of an M4Raw release
name (``<10 digits>_<T1|T2|FLAIR|GRE><NN>``), then the file; the key is stripped and casefolded.
This module binds those functions for the self-indexed routes and the leakage audit, and keeps
the record field names, which the crate does not export. A manifest-v1 record's identity is its
``subject_id`` column only (``resolve.subject_column``). The partition itself is
``spectramr_io.split_records``, reached through ``resolve.split_by_strategy`` and
``strategy_table``.
"""

from __future__ import annotations

from collections.abc import Iterable

from spectramr.core.native_extension import extension_for

__all__ = [
    "CONFIG_OWNED_SPLIT_TYPES",
    "FILE_KEYS",
    "SUBJECT_KEYS",
    "normalise_identities",
    "normalise_identity",
    "record_split_identity",
    "record_split_key",
]

_IO = extension_for(
    "spectramr.data.splits.split_utils resolves split identity in spectramr_io",
    (
        "normalise_identities",
        "normalise_identity",
        "record_split_identity",
        "record_split_key",
    ),
)

#: Record keys that identify a *subject* (patient), strictest to loosest.
SUBJECT_KEYS = ("subject_id", "patient_id", "subject")
#: Record keys that identify an exact *file*, strictest to loosest.
FILE_KEYS = ("relative_path", "primary_path", "file_id", "path", "file", "input")


def normalise_identity(value: object) -> str:
    """``str(value).strip().casefold()``, the form every identity key is compared in."""
    return _IO.normalise_identity(str(value))


def normalise_identities(values: Iterable[object]) -> list[str]:
    """:func:`normalise_identity` of each value, in one crossing into the extension."""
    return _IO.normalise_identities([str(v) for v in values])


#: ``(normalised identity, source)`` of a path, mapping or object, or ``None`` when it carries no
#: subject and no file. ``source`` is one of ``subject_field``, ``subject_label``, ``m4raw_name``
#: or ``file``; a subject field that contradicts a release-form name raises ``ValueError``.
record_split_identity = _IO.record_split_identity
#: The subject as written, else the file, of a path, mapping or object (what ``records_digest``
#: and ``test_split.json`` record); ``ValueError`` for a record with neither.
record_split_key = _IO.record_split_key

#: ``data.split.type`` values that partition the paired-manifest route from config, not split_hint.
CONFIG_OWNED_SPLIT_TYPES = frozenset({"random", "loso_subject", "subjects"})
