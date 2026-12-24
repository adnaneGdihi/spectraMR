"""The patient a record's file name declares, stamped as ``subject_id`` before any split.

The crate reads the patient of an M4Raw release name into the split identity, but
``record_split_key`` and ``records_digest`` still record the file of an unstamped record, and
``guard_splits`` takes no ``naming`` rule. Stamping ``subject_id`` here keeps the recorded digests
and makes the leakage audit and the loader guard refuse what the ``m4raw`` rule refuses.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePath
from typing import Any

from spectramr.data.index.m4raw_identity import m4raw_patient, m4raw_release_patient
from spectramr.data.splits.split_utils import FILE_KEYS, SUBJECT_KEYS, record_split_identity

__all__ = [
    "NAMING_BY_DATASET_TYPE",
    "RELEASE",
    "SUBJECT_FROM_FILE_NAME",
    "DeclaredSubjectError",
    "naming_for",
    "with_declared_subjects",
]


class DeclaredSubjectError(ValueError):
    """A record's file name or subject field cannot name its patient; the audit reports ``refused``."""


#: The crate's ``naming`` rule for every dataset type that has no rule of its own.
RELEASE = "release"

#: ``dataset_type`` -> the ``naming`` rule ``spectramr_io`` reads a patient off a file name with
#: (``load_index``, ``split_records``); every other type takes :data:`RELEASE`.
NAMING_BY_DATASET_TYPE: dict[str, str] = {"m4raw": "m4raw"}

_PATIENT_BY_RULE: dict[str, Callable[[str], str]] = {"m4raw": m4raw_patient}

#: ``dataset_type`` -> the patient a file stem names, for manifests with no subject field.
SUBJECT_FROM_FILE_NAME: dict[str, Callable[[str], str]] = {
    t: _PATIENT_BY_RULE[rule] for t, rule in NAMING_BY_DATASET_TYPE.items()
}


def naming_for(dataset_type: str | None) -> str:
    """The crate ``naming`` rule of ``dataset_type``: ``"m4raw"`` for M4Raw, else ``"release"``."""
    return NAMING_BY_DATASET_TYPE.get(dataset_type or "", RELEASE)


def with_declared_subjects(
    records: Sequence[Mapping[str, Any]], dataset_type: str | None, *, source: str | None = None
) -> list[dict[str, Any]]:
    """Copies of ``records``, with ``subject_id`` read off an M4Raw file name.

    A registered type's rule must parse every record; any other type stamps only the records
    named exactly as the M4Raw release names files and leaves the rest untouched. Precedence:
    subject field > BIDS ``sub-`` label > M4Raw name > file. A subject field equal to the
    record's own file id or stem is no declaration, so the name decides. ``source`` names the
    manifest in the error.

    Raises:
        DeclaredSubjectError: A registered rule cannot parse a name, or a subject field disagrees with
            the patient the name declares.
    """
    rule = SUBJECT_FROM_FILE_NAME.get(dataset_type or "")
    prefix = f"{source}: " if source else ""
    out: list[dict[str, Any]] = []
    for record in records:
        name = record.get("file_id") or next((record[k] for k in FILE_KEYS if record.get(k)), "")
        stem = PurePath(str(name)).name.split(".")[0]
        try:
            subject: str | None = rule(stem) if rule else m4raw_release_patient(stem)
        except ValueError as exc:
            raise DeclaredSubjectError(f"{prefix}{exc}") from exc
        try:
            identity = record_split_identity(record)
        except ValueError:  # a contradicting subject field; refused below with the manifest named
            identity = None
        if subject is None or (
            not rule and identity is not None and identity[1] == "subject_label"
        ):
            out.append(dict(record))
            continue
        key, declared = next(
            ((k, str(record[k])) for k in SUBJECT_KEYS if record.get(k)), ("", subject)
        )
        if declared not in (subject, stem, str(name)):
            raise DeclaredSubjectError(
                f"{prefix}record {name!r} declares {key}={declared!r} but its file name names "
                f"patient {subject!r}; set {key} to {subject!r} or delete it so the name decides."
            )
        out.append({**record, "subject_id": subject})
    return out
