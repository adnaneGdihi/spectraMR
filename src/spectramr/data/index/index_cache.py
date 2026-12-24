"""The key and the copies of ``ManifestLoader``'s per-process memo of ``load_index``.

The leakage audit, the director and the paired test pass each ask ``load_index`` for the same
split; the memo makes that one build. The key is the ``data`` block (every field, so a field
the split does not read can only cost a miss), the partition seed, the few-shot seed the sink
derives when the draw has no declared one, and a digest of each manifest file's bytes, so an
edited manifest never serves a stale split. A directory scan, a missing manifest or a config
with no JSON form is not memoised. Callers get copies: the memo's records never escape. Sensitivity
maps are not in the key, so one added after the first build in a process is not attached.

Cost: host-side, per call: one hash of each manifest file, one JSON dump of ``data`` and one
shallow copy per record (v1 rows are flat dicts of scalars).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.splits.site_split_apply import SiteSplitSink
from spectramr.data.splits.split_provenance import IndexSplit

__all__ = ["CAPACITY", "Built", "Memo", "copy_into", "index_key"]

#: Builds kept per process; the audit, the director and the test pass of one seed share a build,
#: and the least recently used is evicted when an HPO sweep varies the seed.
CAPACITY = 3


@dataclass(frozen=True)
class Built:
    """One ``load_index`` build: the split and the stamps it left in its sink."""

    index: IndexSplit
    sink: SiteSplitSink


class Memo:
    """Builds by key, least recently used first; a ``None`` key is never stored or found."""

    def __init__(self) -> None:
        self._builds: OrderedDict[str, Built] = OrderedDict()

    def __len__(self) -> int:
        return len(self._builds)

    def get(self, key: str | None) -> Built | None:
        if key is None or key not in self._builds:
            return None
        self._builds.move_to_end(key)
        return self._builds[key]

    def put(self, key: str | None, built: Built) -> None:
        if key is None:
            return
        self._builds[key] = built
        while len(self._builds) > CAPACITY:
            self._builds.popitem(last=False)

    def clear(self) -> None:
        self._builds.clear()


def _encode(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, SimpleNamespace):
        return vars(obj)
    if isinstance(obj, (Path, Enum)):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(map(str, obj))
    raise TypeError(f"no JSON form for {type(obj).__name__}")


def _file_digest(raw: str) -> str | None:
    path = Path(PathResolver.resolve(raw, must_exist=False))
    if not path.is_file():
        return None
    return hashlib.blake2b(path.read_bytes(), digest_size=32).hexdigest()


def index_key(
    data: Any, seed: int, derived_few_shot_seed: int | None, *, paired: bool, two: bool
) -> str | None:
    """The memo key of one ``load_index`` call, or ``None`` when the call is not memoised.

    ``paired`` and ``two`` name the route (the paired manifest, or a train and a validation
    manifest); an unset manifest path is a directory scan. ``derived_few_shot_seed`` enters the
    key only when the draw declares no seed of its own.
    """
    source = data.source
    manifests: list[Any] = (
        [source.paired_manifest_path]
        if paired
        else [source.index_path, *([source.validation_index_path] if two else [])]
    )
    if not all(manifests):
        return None
    digests = [_file_digest(str(m)) for m in manifests]
    if None in digests:
        return None
    try:
        config = json.dumps(data, default=_encode, sort_keys=True)
    except TypeError:
        return None
    few = data.split.few_shot
    derived = derived_few_shot_seed if few is not None and few.seed is None else None
    material = json.dumps([config, int(seed), derived, digests])
    return hashlib.sha256(material.encode()).hexdigest()


def _rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(r) for r in records]


def copy_into(built: Built, site_split: SiteSplitSink | None) -> IndexSplit:
    """A copy of ``built``'s split, with its stamps copied into ``site_split``.

    ``test_records`` is extended in place: the director holds that list.
    """
    if site_split is not None:
        site_split.sites = copy.deepcopy(built.sink.sites)
        site_split.few_shot = copy.deepcopy(built.sink.few_shot)
        site_split.test_records.extend(_rows(built.sink.test_records))
    index = built.index
    return IndexSplit(
        train=_rows(index.train),
        val=_rows(index.val),
        test=_rows(index.test),
        partition=copy.deepcopy(index.partition),
    )
