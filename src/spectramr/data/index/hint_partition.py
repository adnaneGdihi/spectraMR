"""The paired route's ``split_hint`` partition; the config-owned one is :mod:`.paired_partition`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.data.index.paired_partition import (
    PAIRED,
    Records,
    build_partition_stamp,
    index_source,
)
from spectramr.data.splits.declared_subjects import RELEASE
from spectramr.data.splits.resolve import normalise_identity, split_by_strategy, subject_column
from spectramr.data.splits.split_provenance import IndexSplit
from spectramr.data.splits.strategy_table import random_strategy, strategy_for

__all__ = ["hint_partition"]


def hint_partition(
    records: Records, data: Any, *, split_seed: int, index: Sequence[Mapping[str, Any]] = ()
) -> IndexSplit:
    """The manifest's ``split_hint`` partition (``split.type`` ``auto``/``manifest``).

    Unpaired records stay on training under ``unpaired_training`` and on validation under
    ``allow_unpaired``. A hint partition with no validation record carves one from training by
    ``validation_fraction`` when ``split.type`` is ``manifest``, and raises under ``auto``.
    """
    split = data.split
    if split.holdout_site or data.enable_test_split:
        raise ValueError(
            "data.split.holdout_site / data.enable_test_split are not applied on the "
            "paired route under split.type auto/manifest. Set split.type to 'random', "
            "'loso_subject' or 'subjects' so the config owns the partition."
        )
    naming = RELEASE
    columns = {
        "subject_id": subject_column(records, index_source(index)),
        "split_hint": [
            None if r.get("split_hint") is None else normalise_identity(r["split_hint"])
            for r in records
        ],
    }
    train, val, test, _ = split_by_strategy(
        records, columns, strategy_for(split, has_hints=True), split_seed, naming=naming
    )
    keep_train, keep_val = data.pairing.unpaired_training, data.pairing.allow_unpaired
    train = [r for r in train if keep_train or r.get("pairing_status") == PAIRED]
    val = [r for r in val if keep_val or r.get("pairing_status") == PAIRED]
    if not val and split.type == "auto":
        raise ValueError(
            "[MANIFEST] The split_hint route found no val records and data.split.type is "
            "'auto', so nothing declares how validation is derived. Declare data.split.type: "
            "'manifest' to carve validation from train by validation_fraction, or 'random', "
            "'loso_subject' or 'subjects' to have the config own the partition."
        )
    if not val and train:
        cols = {"subject_id": subject_column(train, index_source(index))}
        train, val, _, _ = split_by_strategy(
            train, cols, random_strategy(split.validation_fraction), split_seed, naming=naming
        )
    stamp = build_partition_stamp(
        route="split_hint", strategy=split.type, index=index, train=train, val=val, test=test
    )
    return IndexSplit(train=train, val=val, test=test, partition=stamp)
