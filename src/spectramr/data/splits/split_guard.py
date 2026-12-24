"""The execute-stage owner of subject-disjoint splits (SPEC-LIFECYCLE-001 I10).

``DataPipelineDirector.build_dataloaders`` calls :func:`guard_loader_split` once per build, on
the raw datasets, and stamps the returned :data:`SplitHashes` into
``split_provenance["split_hashes"]``. The leakage analysers in ``split_leakage*`` stay as
declare-stage replays for the audit.

The identity, the overlap refusal and the record digest are ``spectramr_io``'s
(``guard_splits``, ``records_digest``; ``splits/guard.rs`` and ``splits/identity.rs``); this
module keeps the role orchestration and the served-record reads. A generator dataset declares
``synthetic`` through a ``synthetic_seed`` record field and is never inferred. A record with no
identity at all raises: it can be neither compared nor digested deterministically.

Cost: one crate call over the record lists at loader build, never per step.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

from spectramr.config.schemas.enums import SplitRole
from spectramr.core.native_extension import extension_for

_IO = extension_for(
    "spectramr.data.splits.split_guard checks split disjointness in spectramr_io",
    ("guard_splits", "records_digest", "SplitLeakError", "SplitIdentityError", "SPLIT_SOURCE_RANK"),
)
_log = logging.getLogger(__name__)

IdentitySource = Literal["subject_field", "subject_label", "m4raw_name", "file", "synthetic"]

#: Strongest to weakest: a split is stamped with the weakest source any of its records used.
SOURCE_RANK: dict[str, int] = dict(_IO.SPLIT_SOURCE_RANK)

#: One subject (or file, when no subject is recorded) sits in two splits (a ``ValueError``).
SplitLeakError: type[ValueError] = _IO.SplitLeakError
#: A record carries no subject, file or synthetic seed, so no split can be checked for it.
SplitIdentityError: type[ValueError] = _IO.SplitIdentityError
#: SHA-256 hex of a split's sorted ``[subject key, file name]`` rows. Not the file bytes: copies
#: of one manifest on two clusters differ in ``data_root`` and ``generated_at`` yet name the same
#: records, and must verify against each other.
records_digest = _IO.records_digest


class SplitHashEntry(TypedDict):
    """What one split held when the loader was built."""

    records_sha256: str
    n_records: int
    n_identities: int
    identity_source: IdentitySource


#: Split name (``train``, ``val``, ``test``, ...) to its stamp.
SplitHashes = dict[str, SplitHashEntry]


@runtime_checkable
class SplitRecords(Protocol):
    """A self-indexed dataset that can name the records it serves."""

    def split_records(self) -> Sequence[Mapping[str, Any]]:
        """The records this split serves, one mapping per index item."""
        ...


def assert_disjoint_subjects(
    splits: Mapping[str, Sequence[Any]], *, dataset: str
) -> SplitHashes:
    """Raise when two splits share an identity; otherwise return each split's stamp.

    SPEC-LIFECYCLE-001 I10, run by ``spectramr_io.guard_splits``. ``splits`` maps a split name
    to its records. Every pair of splits is compared on the identity (subject, else ``sub-*``
    label, else the patient of an M4Raw release name, else file, or the declared synthetic seed)
    and then on the exact file key, so two sides that resolve to
    different identity sources still cannot share a file. The error names the two splits,
    the identity source and up to 20 overlapping ids. A single-split mapping (the evaluation
    role's served side) is only hashed. A split is stamped with the weakest source its records
    used; an empty one is stamped ``file`` with zero records.

    Cost: host-side, one crate call per loader build.

    Raises:
        SplitLeakError: An identity or a file appears in two splits.
        SplitIdentityError: A record has no identity, or its subject field contradicts the
            patient its release-form name names.
        MissingFileIdError: A record has no ``file_id`` (named with ``dataset``).
    """
    stamps = _IO.guard_splits({name: list(records) for name, records in splits.items()}, dataset)
    _log.debug("split guard (spectramr_io.guard_splits) on %s: %s", dataset, stamps)
    return {name: SplitHashEntry(**stamp) for name, stamp in stamps.items()}


def split_records_of(ds: Any, dataset_type: str | None = None) -> list[Any]:
    """The records a self-indexed dataset serves, read through ``split_records()``.

    SPEC-LIFECYCLE-001 I10. Cost: host-side, once per loader build.

    Raises:
        TypeError: ``ds`` builds its own split but exposes no ``split_records()``.
    """
    method = getattr(ds, "split_records", None)
    if not callable(method):
        raise TypeError(
            f"dataset_type={dataset_type!r} ({type(ds).__name__}) builds its own split but "
            "exposes no split_records(), so the split guard cannot check it for subject leakage."
        )
    return list(method())


def file_records(items: Iterable[Any], key: str | None = None) -> list[dict[str, Any]]:
    """Index items as split records: a bare path, a mapping, or the path a mapping holds at ``key``."""
    if key is not None:
        return [{"path": str(item[key]), "file_id": Path(str(item[key])).stem} for item in items]
    return [
        {"path": str(i), "file_id": Path(str(i)).stem}
        if isinstance(i, (str, PathLike))
        else dict(i)
        for i in items
    ]


def served_split_records(
    indexes: tuple[Sequence[Any], Sequence[Any]] | None,
    datasets: tuple[Any, Any],
    dataset_type: str,
) -> dict[str, list[Any]]:
    """The train/val records a build serves: the pre-split index, else each dataset's own."""
    if indexes is not None:
        return {"train": list(indexes[0]), "val": list(indexes[1])}
    train_ds, val_ds = datasets
    return {
        "train": split_records_of(train_ds, dataset_type),
        "val": split_records_of(val_ds, dataset_type),
    }


def guard_loader_split(
    role: SplitRole | str,
    train: Sequence[Any],
    val: Sequence[Any],
    *,
    dataset: str,
    domain_train: Sequence[Any] | None = None,
    test: Sequence[Any] = (),
) -> SplitHashes:
    """The director's one guard call: a training build compares, an evaluation copy only hashes.

    ``EVALUATION`` copies point both manifests at the served set on purpose, so only ``val`` is
    hashed; its disjointness from training belongs to the factory that made the copy. Under
    multi-domain training ``domain_train`` (the union of the domains' trains) is the served
    train side, and ``train`` (the parent's own, never served) is not compared. ``test`` holds
    the records ``data.split.test_sites`` dropped; when non-empty it is compared too, so a
    subject scanned at a test site and elsewhere cannot train.

    Raises:
        ValueError: ``role`` is not a :class:`SplitRole` value.
        SplitLeakError: Two of the served train, val and test share a subject or a file.
        MissingFileIdError: A served record has no ``file_id``.
    """
    if SplitRole(role) is SplitRole.EVALUATION:
        return assert_disjoint_subjects({"val": val}, dataset=dataset)
    served = train if domain_train is None else domain_train
    splits = {"train": served, "val": val, **({"test": test} if test else {})}
    return assert_disjoint_subjects(splits, dataset=dataset)


__all__ = [
    "SOURCE_RANK",
    "IdentitySource",
    "SplitHashEntry",
    "SplitHashes",
    "SplitIdentityError",
    "SplitLeakError",
    "SplitRecords",
    "assert_disjoint_subjects",
    "file_records",
    "guard_loader_split",
    "records_digest",
    "served_split_records",
    "split_records_of",
]
