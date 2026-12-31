"""The paired-manifest route: which v1 records it serves and how it partitions them (NN 17).

A paired manifest v1 lists every file of the dataset; the route serves the records whose
``pairing_status`` is one of :data:`PAIRING_STATUSES` (``paired``, ``unpaired_ulf``, the crate's
values) and leaves target-side and auxiliary files out. The partition is the config's
(``split.type`` other than ``auto``/``manifest``, or ``enable_test_split``) or the manifest's
``split_hint`` (:mod:`.hint_partition`). Both group by subject, so a subject's repeat scans land in
one split, and an unpaired record never enters a scored validation or test partition of the
config-owned route.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.config.schemas.data.constants import (
    DICOM_DATASET_TYPE,
    is_paired_nifti_dataset_type,
)
from spectramr.data.splits.declared_subjects import RELEASE
from spectramr.data.splits.resolve import split_by_strategy, subject_column
from spectramr.data.splits.split_provenance import IndexSplit, PartitionStamp
from spectramr.data.splits.split_utils import CONFIG_OWNED_SPLIT_TYPES
from spectramr.data.splits.strategy_table import strategy_for

__all__ = [
    "PAIRING_STATUSES",
    "base_contrast",
    "build_partition_stamp",
    "declares_carved_test",
    "declares_hint_test",
    "declares_paired_test",
    "declares_test_set_in",
    "declares_twin_heldout",
    "holdout_site_on_paired_route",
    "index_source",
    "is_config_owned",
    "paired_population",
    "partition_paired_records",
    "reads_paired_manifest",
    "refuse_ignored_targets",
]

Records = list[dict[str, Any]]
#: The crate's ``pairing_status`` values the paired route serves.
PAIRED, UNPAIRED = "paired", "unpaired_ulf"
PAIRING_STATUSES = frozenset({PAIRED, UNPAIRED})
#: The field-strength tag the crate's BIDS scan appends to a contrast (``T1w_64mT``, ``FLAIR_3T``).
_FIELD_TAG = re.compile(r"_\d+(?:\.\d+)?m?T$", re.IGNORECASE)


def base_contrast(name: str) -> str:
    """``name`` without its field-strength tag, upper-cased: ``T1w_64mT`` and ``t1w`` give ``T1W``."""
    return _FIELD_TAG.sub("", str(name)).upper()


def is_config_owned(data: Any) -> bool:
    """Whether the config, not the manifest's ``split_hint``, partitions this arm."""
    split_type = data.split.type
    if split_type in CONFIG_OWNED_SPLIT_TYPES:
        return True
    return split_type == "auto" and bool(data.enable_test_split)


def _read(block: Any, name: str) -> Any:
    # The audit's corpus walk holds only the raw YAML mapping; the loaders hold the typed block.
    return block.get(name) if isinstance(block, Mapping) else getattr(block, name, None)


def declares_paired_test(data: Any) -> bool:
    """Whether the config declares a held-out test partition on the paired route."""
    return bool(_read(data, "enable_test_split")) or bool(
        _read(_read(data, "split"), "test_subjects")
    )


def reads_paired_manifest(data: Any) -> bool:
    """Whether the split comes from ``data.source.paired_manifest_path``: always for the paired NIfTI
    types, and for ``dicom``, which has one type for single volumes and pairs, where it is set."""
    dataset_type = _read(data, "dataset_type")
    return is_paired_nifti_dataset_type(dataset_type) or (
        dataset_type == DICOM_DATASET_TYPE
        and bool(_read(_read(data, "source"), "paired_manifest_path"))
    )


def refuse_ignored_targets(dataset_type: str, *sides: Sequence[Mapping[str, Any]]) -> None:
    """Raise where records of ``data.source.index_path`` name a target, which that route never serves."""
    pairs = [r for side in sides for r in side if r.get("target_path")]
    if pairs:
        raise ValueError(
            f"{len(pairs)} records of data.source.index_path name a target_path, which dataset_type "
            f"{dataset_type!r} does not serve from there: give the manifest as "
            "data.source.paired_manifest_path (with dataset_type 'nifti_paired' for NIfTI), or list "
            "single volumes."
        )


def declares_hint_test(data: Any) -> bool:
    """Whether the test set is the ``split_hint`` test side of ``data.source.index_path``
    (``split.type: manifest`` and ``enable_test_split``; owner ruling 2026-12-17)."""
    source = _read(data, "source")
    return (
        bool(_read(data, "enable_test_split"))
        and _read(_read(data, "split"), "type") == "manifest"
        and bool(_read(source, "index_path"))
        and not _read(source, "paired_manifest_path")
    )


def declares_carved_test(data: Any) -> bool:
    """Whether the test set is a seeded ``test_split`` fraction carved from the pool manifest
    ``data.source.index_path`` (``split.type: random`` and ``enable_test_split``; owner ruling
    2026-12-17)."""
    source = _read(data, "source")
    return (
        bool(_read(data, "enable_test_split"))
        and _read(_read(data, "split"), "type") == "random"
        and bool(_read(source, "index_path"))
        and not _read(source, "paired_manifest_path")
    )


def declares_test_set_in(data: Any) -> bool:
    """Whether a ``data`` block (typed or raw mapping) names a held-out test set.

    A test manifest, a config-owned test partition of a paired manifest, or the hint test side
    or a carved test fraction of a pool manifest. The one predicate the loaders and the audit
    witness both read.
    """
    source = _read(data, "source")
    if _read(source, "test_index_path") or declares_hint_test(data) or declares_carved_test(data):
        return True
    if declares_twin_heldout(data):
        return True
    return bool(_read(source, "paired_manifest_path")) and declares_paired_test(data)


def declares_twin_heldout(data: Any) -> bool:
    """Whether the route holds out its own patients (``scanner_twin``: no manifest, a seeded set)."""
    return str(_read(data, "dataset_type")) == "scanner_twin"


def holdout_site_on_paired_route(data: Any) -> bool:
    """Whether a ``data`` block (typed or raw) sets ``split.holdout_site`` on a paired manifest.

    The paired route raises on it at load under every ``split.type``; the audit reads this
    predicate so it refuses the same arms before a job is queued.
    """
    source = _read(data, "source")
    return bool(_read(source, "paired_manifest_path")) and bool(
        _read(_read(data, "split"), "holdout_site")
    )


def index_source(index: Sequence[Mapping[str, Any]]) -> str:
    """How a refusal names the records: the manifest the crate read them from."""
    return " + ".join(str(i.get("source_path")) for i in index) or "the records"


def paired_population(records: Records, data: Any) -> Records:
    """The records the paired route serves: a pairing status, the declared contrasts, a target
    under ``hf_to_ulf``.

    Raises:
        ValueError: a record carries a pairing status the route does not know, or
            ``pairing.hf_resolution`` is set (manifest v1 has no column for it).
    """
    pairing = data.pairing
    if pairing.hf_resolution is not None:
        raise ValueError(
            f"data.pairing.hf_resolution={pairing.hf_resolution!r} filters on a manifest column "
            "that manifest v1 does not carry; remove the knob."
        )
    unknown = {r["pairing_status"] for r in records if r.get("pairing_status")} - PAIRING_STATUSES
    if unknown:
        raise ValueError(
            f"paired manifest records carry pairing_status {sorted(unknown)}; the paired route "
            f"serves {sorted(PAIRING_STATUSES)} only."
        )
    out = [r for r in records if r.get("pairing_status") in PAIRING_STATUSES]
    if pairing.contrasts:
        wanted = {base_contrast(c) for c in pairing.contrasts}
        out = [r for r in out if base_contrast(r.get("contrast", "")) in wanted]
    if pairing.bidirectional_mode == "hf_to_ulf":
        out = [r for r in out if r.get("target_path")]
    return out


def build_partition_stamp(
    *,
    route: str,
    strategy: str,
    train: Records,
    val: Records,
    test: Records,
    index: Sequence[Mapping[str, Any]] = (),
    unpaired_records: int | None = None,
    unpaired_held_out_dropped: int | None = None,
    unpaired_in_train: bool | None = None,
    seed: int | None = None,
) -> PartitionStamp:
    """The applied split, for ``provenance.json``: subject ids, counts, the crate's reads and the
    seed of a seeded partition."""

    def ids(items: Records) -> list[str]:
        return sorted({str(r["subject_id"]) for r in items if r.get("subject_id")})

    return PartitionStamp(
        route=route,
        strategy=strategy,
        index=tuple(dict(p) for p in index),
        records={"train": len(train), "val": len(val), "test": len(test)},
        subjects={"train": ids(train), "val": ids(val), "test": ids(test)},
        unpaired_records=unpaired_records,
        unpaired_held_out_dropped=unpaired_held_out_dropped,
        unpaired_in_train=unpaired_in_train,
        seed=seed,
    )


def partition_paired_records(
    records: Records, data: Any, *, split_seed: int, index: Sequence[Mapping[str, Any]] = ()
) -> IndexSplit:
    """Partition the route's records by the config (``strategy_table.strategy_for``).

    One ``spectramr_io.split_records`` call over the paired records' subject column;
    ``split_seed`` seeds the ``random`` shuffle. Unpaired records join training under
    ``pairing.unpaired_training`` unless their subject is held out.

    Raises:
        ValueError: On any declaration this route cannot honour (holdout_site, a
            conflicting manifest split, an empty split); the crate raises on the rest.
    """
    split = data.split
    if split.holdout_site:
        raise ValueError(
            "data.split.holdout_site is site-level and is not applied on the paired-manifest "
            "route (its records carry subject ids, not sites). Hold subjects out with "
            "split.type='subjects' and val_subjects, or split.type='loso_subject'."
        )
    test_declared = declares_paired_test(data)
    if split.type == "manifest" and test_declared:
        raise ValueError(
            "split.type='manifest' takes its partition from the manifest split_hint, but "
            "data.enable_test_split / split.test_subjects also declare one. Pick one owner."
        )
    if not is_config_owned(data):
        raise ValueError(f"split.type={split.type!r} is not a config-owned partition.")
    with_ids = list(zip(records, subject_column(records, index_source(index)), strict=True))
    paired_ids = [(r, sid) for r, sid in with_ids if r.get("pairing_status") == PAIRED]
    unpaired = [(r, sid) for r, sid in with_ids if r.get("pairing_status") != PAIRED]
    paired = [r for r, _ in paired_ids]
    test_frac = float(data.test_split) if data.enable_test_split else 0.0
    strategy = strategy_for(split, test_fraction=test_frac)
    columns = {"subject_id": [sid for _, sid in paired_ids]}
    train, val, test, _ = split_by_strategy(
        paired, columns, strategy, split_seed, naming=RELEASE
    )
    if split.type in ("random", "auto") and split.validation_fraction > 0 and not val:
        raise ValueError("validation_fraction carves no validation subject from the pool.")
    if test_declared and not test:
        raise ValueError(
            "a held-out test partition is declared but carves no paired test record; "
            "check data.test_split / split.test_subjects against the manifest subjects."
        )
    held_out = set(subject_column(val + test, index_source(index)))
    admitted = [r for r, sid in unpaired if sid not in held_out]
    if admitted and data.pairing.unpaired_training:
        # A held-out subject's unpaired sessions would leak its anatomy into training.
        train = train + admitted
    if not train:
        raise ValueError("config-owned partition leaves the training split empty.")
    return IndexSplit(
        train=train,
        val=val,
        test=test,
        partition=build_partition_stamp(
            route="config_owned",
            strategy=split.type,
            index=index,
            train=train,
            val=val,
            test=test,
            unpaired_records=len(unpaired),
            unpaired_held_out_dropped=len(unpaired) - len(admitted),
            unpaired_in_train=bool(data.pairing.unpaired_training),
            seed=split_seed if strategy["kind"] == "random" else None,
        ),
    )
