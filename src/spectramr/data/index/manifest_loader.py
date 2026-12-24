"""The one owner of the loader's index and split (data SSOT, non-negotiable 17).

:meth:`ManifestLoader.load_index` reads every manifest route through ``spectramr_io`` (manifest
v1 only; see :mod:`.manifest_v1`): a pool manifest is split by the crate while it is read; a
directory with no manifest is scanned by the crate's profile; the paired route and a pool the
config narrows first (a contrast filter, a site read off file names) are read whole and the
narrowed records split by the same crate splitter. :meth:`ManifestLoader.split_records` is the
split of the self-indexed routes, which build their own records.

A build is memoised per process (:mod:`.index_cache`) and shared by the leakage audit, the director
and the test pass. Cost: host-side, one or two crate calls and one pass over the records per build.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from spectramr.config.schemas.data.constants import is_paired_nifti_dataset_type
from spectramr.data.index.hint_partition import hint_partition
from spectramr.data.index.index_cache import Built, Memo, copy_into, index_key
from spectramr.data.index.manifest_source import manifest_source
from spectramr.data.index.manifest_v1 import WHOLE
from spectramr.data.index.paired_partition import (
    build_partition_stamp,
    declares_carved_test,
    declares_hint_test,
    index_source,
    is_config_owned,
    paired_population,
    partition_paired_records,
)
from spectramr.data.splits.declared_subjects import naming_for, with_declared_subjects
from spectramr.data.splits.resolve import identity_column, split_by_strategy, subject_column
from spectramr.data.splits.site_split_apply import (
    SiteSplitSink,
    finish_sides,
    partition_pre_split,
    pool_columns,
    side_select,
)
from spectramr.data.splits.split_provenance import IndexSplit
from spectramr.data.splits.split_utils import record_split_key
from spectramr.data.splits.strategy_table import strategy_for

logger = logging.getLogger(__name__)

__all__ = ["IndexSplit", "ManifestLoader", "select_contrasts"]

Records = list[dict[str, Any]]
_SITE_KNOBS = ("holdout_site", "test_sites", "train_sites")


def _keeps(record: dict[str, Any], wanted: Sequence[str] | None) -> bool:
    if not wanted:
        return True
    name = str(record.get("file_id", "")).upper()
    return any(c.upper() in name for c in wanted)


def select_contrasts(
    records: Records, contrasts: Sequence[str] | None, target_contrasts: Sequence[str] | None
) -> Records:
    """The records whose file name names an input and a target contrast (substring, any case)."""
    return [r for r in records if _keeps(r, contrasts) and _keeps(r, target_contrasts)]


def _contrast_filter(records: Records, data: Any, source: str) -> Records:
    """``records`` stamped with the patient each file name declares, narrowed to the contrasts."""
    stamped = with_declared_subjects(records, data.dataset_type, source=source)
    return select_contrasts(stamped, data.pairing.contrasts, data.pairing.target_contrasts)


def _sensitivity_params(data: Any) -> tuple[str | None, str]:
    """``sensitivity_root`` / ``sensitivity_suffix`` from ``extra_params`` (the dataset's wins)."""
    root, suffix = None, "_coil_maps.pt"
    for params in (
        getattr(data, "extra_params", None),
        *(getattr(d, "extra_params", None) for d in (getattr(data, "datasets", None) or [])[:1]),
    ):
        if params and params.get("sensitivity_root"):
            root = params["sensitivity_root"]
            suffix = params.get("sensitivity_suffix", suffix)
    return root, suffix


def _require_train(train: Records) -> None:
    if not train:
        raise RuntimeError("Train split is empty. Check data paths/manifests.")


def _attach_sensitivity(records: Records, data: Any) -> None:
    """Point each record without a manifest ``coil_map_path`` at its map under the declared root."""
    root, suffix = _sensitivity_params(data)
    if not root:
        return
    for r in records:
        if "sensitivity_path" not in r:
            candidate = Path(root) / f"{r['file_id']}{suffix}"
            if candidate.exists():
                r["sensitivity_path"] = str(candidate)


class ManifestLoader:
    """The loader's index and split; every route reads through ``spectramr_io``."""

    _memo: ClassVar[Memo] = Memo()

    @classmethod
    def clear_cache(cls) -> None:
        cls._memo.clear()

    @classmethod
    def load_index(
        cls, data: Any, seed: int, site_split: SiteSplitSink | None = None
    ) -> IndexSplit:
        """The train/val/test records of ``data`` and the stamp of how they were split.

        ``seed`` is ``SeedPlan.partition_seed(dataset_type)``. Test sites, caps and the few-shot
        draw are stamped into ``site_split``. A call whose key (:func:`.index_cache.index_key`)
        was built before in this process gets a copy of that build.

        Raises:
            ManifestRefusedError: a declared manifest is missing, a pickle or not manifest v1, or no
                source is declared.
            ValueError: the crate or the route refuses the declared split.
        """
        paired = is_paired_nifti_dataset_type(data.dataset_type)
        two = not paired and bool(data.source.validation_index_path)
        derived = None if site_split is None else site_split.derived_few_shot_seed
        key = index_key(data, seed, derived, paired=paired, two=two)
        built = cls._memo.get(key)
        if built is None:
            sink = SiteSplitSink(derived_few_shot_seed=derived)
            built = Built(cls._build(data, seed, sink, paired=paired, two=two), sink)
            cls._memo.put(key, built)
        out = copy_into(built, site_split)
        logger.info(
            "[DATASET] %s split: train=%d val=%d test=%d",
            out.partition.route, len(out.train), len(out.val), len(out.test),
        )
        return out

    @classmethod
    def _build(
        cls, data: Any, seed: int, sink: SiteSplitSink, *, paired: bool, two: bool
    ) -> IndexSplit:
        if paired or two:
            # These routes decide train and val first; test sites, caps and few-shot come after.
            out = (cls._paired if paired else cls._two_manifests)(data, seed)
            source = index_source(out.partition.index)
            train, val = partition_pre_split(
                data.split, out.train, out.val, sink, seed=seed, source=source
            )
            return replace(out, train=train, val=val)
        return cls._pool(data, seed, sink)

    @staticmethod
    def _paired(data: Any, seed: int) -> IndexSplit:
        v1 = manifest_source(data, "paired_manifest_path").read(WHOLE, seed)
        records = paired_population(v1.records, data)
        route = partition_paired_records if is_config_owned(data) else hint_partition
        return route(records, data, split_seed=seed, index=[v1.provenance])

    @staticmethod
    def _two_manifests(data: Any, seed: int) -> IndexSplit:
        sources = [manifest_source(data, attr) for attr in ("index_path", "validation_index_path")]
        reads = [src.read(WHOLE, seed) for src in sources]
        train, val = (
            _contrast_filter(v.records, data, src.path) for v, src in zip(reads, sources, strict=True)
        )
        _attach_sensitivity(train + val, data)
        _require_train(train)
        stamp = build_partition_stamp(
            route="manifest_files", strategy="manifest_files",
            index=[v.provenance for v in reads], train=train, val=val, test=[],
        )
        return IndexSplit(train, val, [], stamp)

    @staticmethod
    def _pool(data: Any, seed: int, site_split: SiteSplitSink | None) -> IndexSplit:
        split = data.split
        source = manifest_source(data, "index_path")
        carved = declares_carved_test(data)
        frac = float(data.test_split) if carved else 0.0
        if split.type == "manifest" and any(getattr(split, k, None) for k in _SITE_KNOBS):
            raise ValueError(f"data.split.{'/'.join(_SITE_KNOBS)} are not applied under 'manifest'.")
        strategy = strategy_for(split, test_fraction=frac, has_hints=split.type == "manifest")
        wants_contrast = data.pairing.contrasts or data.pairing.target_contrasts
        narrowed = strategy.get("axis") == "site" or bool(wants_contrast)
        drawn = side_select(split, site_split)
        if not narrowed:
            # The crate splits, caps and draws while it reads.
            v1 = source.read(strategy, seed, drawn.select)
            train, val, test = v1.sides()
            table, chosen = v1.records, v1.few_shot
        else:
            v1 = source.read(WHOLE, seed)
            table = _contrast_filter(v1.records, data, source.path)
            columns = pool_columns(
                table, split, strategy, subject_column(table, source.path), source.naming
            )
            train, val, test, chosen = split_by_strategy(
                table, columns, strategy, seed, drawn.select, naming=source.naming
            )
        _attach_sensitivity(train + val + test, data)
        _require_train(train)
        if (carved or declares_hint_test(data)) and not test:
            held = f"in a test_split={frac} carve" if carved else "hinted 'test'"
            raise ValueError(
                f"data.enable_test_split declares a test side of {source.path}, and that "
                f"manifest carries no record {held}."
            )
        finish_sides(split, train, val, test, site_split, drawn=drawn, table=table, selected=chosen)
        index = {**v1.provenance, "strategy": strategy} if narrowed else v1.provenance
        stamp = build_partition_stamp(
            route="directory" if source.profile else "manifest",
            strategy=split.type,
            index=[index],
            train=train, val=val, test=test,
            seed=seed if strategy.get("kind") == "random" else None,
        )
        return IndexSplit(train, val, test, stamp)

    @staticmethod
    def split_records[T](
        items: Sequence[T],
        data: Any,
        seed: int,
        *,
        key: Callable[[T], Hashable] = record_split_key,
    ) -> tuple[list[T], list[T]]:
        """``(train, val)`` of a self-indexed route's own records, by the strategy ``data.split``
        declares (``strategy_table.strategy_for``), grouped by ``key``.

        Raises:
            ValueError: the strategy carves a test side, which these routes do not serve.
        """
        strategy = strategy_for(data.split)
        naming = naming_for(data.dataset_type)
        columns = pool_columns(items, data.split, strategy, identity_column(items, key), naming)
        train, val, test, _ = split_by_strategy(items, columns, strategy, seed, naming=naming)
        if test:
            raise ValueError(
                f"dataset_type={data.dataset_type!r} builds its own records and serves train and "
                "validation only, but data.split carves a test side."
            )
        return train, val
