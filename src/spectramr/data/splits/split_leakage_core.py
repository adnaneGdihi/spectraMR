"""Split-leakage building blocks: the report type, the manifest reads and overlap comparison.

The analyzers in :mod:`spectramr.data.splits.split_leakage` are built on these. A declared
manifest is read by the loader's own reader. A manifest absent from this host is a reason to
skip (manifests are gitignored); a present manifest the loader refuses is a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from spectramr.data.splits.split_utils import (
    FILE_KEYS as _FILE_KEYS,
)
from spectramr.data.splits.split_utils import (
    record_split_identity,
)

__all__ = ["SplitLeakageReport", "SplitStatus", "read_declared", "read_present"]

#: Cap on how many overlapping identities we surface (keep messages bounded).
_OVERLAP_SAMPLE_CAP = 20


class SplitStatus(StrEnum):
    """Outcome of a split-overlap analysis; see :class:`SplitLeakageReport`."""

    LEAK = "leak"
    CLEAN = "clean"
    REFUSED = "refused"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class SplitLeakageReport:
    """Outcome of a train/val overlap analysis.

    Attributes
    ----------
    status:
        ``"leak"`` (overlap found), ``"clean"`` (no overlap), ``"refused"`` (the
        loader raises on these records, so the run cannot start: a failure), or
        ``"skipped"`` (indeterminate — manifests absent locally, or a strategy
        resolved only at runtime). ``"skipped"`` is neither pass nor fail.
    mode:
        Which split regime was analysed: ``"explicit_manifest"``,
        ``"single_index"``, ``"loso"``, ``"directory"``, or ``"unknown"``.
    key_kind:
        ``"subject"`` or ``"file"`` — which identity flagged the leak
        (``None`` when clean/skipped).
    overlap:
        A bounded sample of the overlapping identities.
    n_train, n_val:
        Record counts per split (0 when skipped).
    detail:
        Human-readable one-line explanation.
    """

    status: SplitStatus
    mode: str
    key_kind: str | None
    overlap: tuple[str, ...]
    n_train: int
    n_val: int
    detail: str


def _first_key(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for k in keys:
        v = record.get(k)
        if v:
            return str(v)
    return None


def _split_identities(
    records: list[dict[str, Any]],
) -> tuple[set[str], set[str], int]:
    """Subject keys, file-fallback keys, and the count of unidentifiable records.

    Identity is ``record_split_identity``'s, the same key the splitter groups on,
    so a subject named only by a ``sub-*`` path label is still one subject here.
    """
    subjects: set[str] = set()
    files: set[str] = set()
    unidentified = 0
    for r in records:
        identity = record_split_identity(r)
        if identity is None:
            unidentified += 1
        elif identity[1] == "file":
            files.add(identity[0])
        else:
            subjects.add(identity[0])
    return subjects, files, unidentified


def _file_ids(records: list[dict[str, Any]]) -> set[str]:
    return {s for r in records if (s := _first_key(r, _FILE_KEYS)) is not None}


def read_present(path: str, key: str = "manifest") -> tuple[list[dict[str, Any]] | None, str]:
    """Every record of a declared v1 manifest; ``(None, reason)`` only when it is absent from this host.

    The read is the loader's own (``spectramr_io.manifest_read``). A manifest that is present but
    pickled, not v1 or refused by the crate raises
    :class:`~spectramr.data.index.manifest_v1.ManifestRefusedError` (a ``ValueError``) carrying the
    crate's reason: the run refuses it on every host, so it is a failure, not an indeterminate skip.
    """
    from spectramr.data.index.manifest_v1 import ManifestAbsentError, read_v1

    try:
        return read_v1(path, knob=f"data.source.{key}").records, ""
    except ManifestAbsentError as exc:
        return None, str(exc)


def read_declared(path: str, key: str = "manifest") -> tuple[list[dict[str, Any]] | None, str]:
    """Every record of a declared v1 manifest; ``(None, reason)`` when this host cannot read it.

    Tolerant form of :func:`read_present` for best-effort checks: an absent, pickled or non-v1
    manifest is a reason to skip, never a crash. The leakage analyzers use :func:`read_present`.
    """
    from spectramr.data.index.manifest_v1 import ManifestRefusedError

    try:
        return read_present(path, key)
    except ManifestRefusedError as exc:
        return None, str(exc)


def _overlap_report(
    mode: str,
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    *,
    sides: tuple[str, str] = ("train", "validation"),
) -> SplitLeakageReport:
    """Compare two record lists on subject identity first, then file identity.

    ``sides`` names the two lists in the detail text; the held-out analysis
    passes ``("training pool", "held-out test")``.
    """
    left, right = sides
    subj_l, file_key_l, unid_l = _split_identities(train)
    subj_r, file_key_r, unid_r = _split_identities(val)
    subj_overlap = sorted(subj_l & subj_r)
    if subj_overlap:
        return SplitLeakageReport(
            status=SplitStatus.LEAK,
            mode=mode,
            key_kind="subject",
            overlap=tuple(subj_overlap[:_OVERLAP_SAMPLE_CAP]),
            n_train=len(train),
            n_val=len(val),
            detail=(
                f"{len(subj_overlap)} subject id(s) appear in BOTH the {left} "
                f"and {right} split (keyed by record_split_key: subject field, "
                "else BIDS sub-* label) — patient-level data leakage."
            ),
        )
    file_overlap = sorted((_file_ids(train) & _file_ids(val)) | (file_key_l & file_key_r))
    if file_overlap:
        return SplitLeakageReport(
            status=SplitStatus.LEAK,
            mode=mode,
            key_kind="file",
            overlap=tuple(file_overlap[:_OVERLAP_SAMPLE_CAP]),
            n_train=len(train),
            n_val=len(val),
            detail=(
                f"{len(file_overlap)} file path(s) appear in BOTH splits — the "
                f"same on-disk volume is used for {left} and {right}."
            ),
        )
    if unid_l or unid_r:
        return SplitLeakageReport(
            status=SplitStatus.SKIPPED,
            mode=mode,
            key_kind=None,
            overlap=(),
            n_train=len(train),
            n_val=len(val),
            detail=(
                f"{unid_l} {left} and {unid_r} {right} record(s) are unidentifiable "
                "(record_split_key finds no subject or file field); disjointness is "
                "UNVERIFIED for them."
            ),
        )
    return SplitLeakageReport(
        status=SplitStatus.CLEAN,
        mode=mode,
        key_kind=None,
        overlap=(),
        n_train=len(train),
        n_val=len(val),
        detail=f"{left} and {right} splits are disjoint (keyed by record_split_key).",
    )


def _skipped(
    mode: str, detail: str, *, status: SplitStatus = SplitStatus.SKIPPED
) -> SplitLeakageReport:
    return SplitLeakageReport(
        status=status,
        mode=mode,
        key_kind=None,
        overlap=(),
        n_train=0,
        n_val=0,
        detail=detail,
    )


def _refused(mode: str, exc: ValueError) -> SplitLeakageReport:
    """The loader raises ``exc`` on these records; the audit reports that refusal as a failure."""
    return _skipped(mode, str(exc), status=SplitStatus.REFUSED)
