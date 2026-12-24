"""Per-sample group labels: field, vendor, site, contrast, pathology, anatomy (SPEC-LIFECYCLE-001 D12).

Each record resolves to one :class:`GroupTuple`. An axis is read from the record key that
:data:`AXIS_SOURCES` names, else from a run-level constant, else the build raises
:class:`GroupLabelError` naming the record and the axis. The vocabulary is run-level: it is
built once over the train and validation records, and each sample carries only its integer
``group_index``. A tuple that the vocabulary does not hold gets :data:`OUT_OF_VOCABULARY`.

The site axis is ``site_resolver.record_site`` (``metadata.site``, else the explicit
``data.split.site_file_name_pattern``; never ``systemVendor``), the resolver the site split uses.
No record-level pathology producer exists, so pathology is satisfied only by constants.

Cost: host-side, once per loader build; one dict lookup per item in ``__getitem__``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import torch
from torch.utils.data import Dataset

from spectramr.config.schemas.data.groups import coerce_group_label
from spectramr.config.schemas.enums import GroupAxis
from spectramr.data.splits.site_resolver import SITE_SOURCE, record_name, site_group_label

__all__ = [
    "AXIS_SOURCES",
    "DEFAULT_REQUIRED_AXES",
    "OUT_OF_VOCABULARY",
    "GroupLabelError",
    "GroupTaggedDataset",
    "GroupTuple",
    "GroupVocabulary",
    "build_group_vocabulary",
    "group_indices_by_path",
    "require_group_tuple",
]

#: ``group_index`` of a sample whose tuple the run's vocabulary does not hold. Eval and infer
#: stamp it; whether a consumer rejects or raises on it is decided by U4 and F11.
OUT_OF_VOCABULARY: int = -1

#: Default of ``data.groups.required_axes``: nothing is required, nothing raises.
DEFAULT_REQUIRED_AXES: tuple[GroupAxis, ...] = ()

#: The record keys that feed each axis, first match wins. A dotted key reads a nested mapping.
#: ``systemVendor`` is deliberately absent from the site sources: a vendor is not a site.
AXIS_SOURCES: Mapping[GroupAxis, tuple[str, ...]] = MappingProxyType(
    {
        GroupAxis.FIELD: ("field_strength",),
        GroupAxis.VENDOR: ("vendor",),
        GroupAxis.SITE: (SITE_SOURCE,),
        GroupAxis.CONTRAST: ("contrast",),
        GroupAxis.PATHOLOGY: (),
        GroupAxis.ANATOMY: ("anatomy",),
    }
)


class GroupLabelError(ValueError):
    """A required group axis has no usable record key or constant, or two paths disagree."""


class GroupTuple(NamedTuple):
    """One sample's group; ``None`` marks an axis the run does not group on."""

    field_strength_t: float | None
    vendor: str | None
    site: str | None
    contrast: str | None
    pathology: str | None
    anatomy: str | None


def _sort_key(t: GroupTuple) -> tuple[tuple[bool, Any], ...]:
    # None sorts before any value on the same axis; two values on one axis share a type.
    return tuple((v is not None, v) for v in t)


@dataclass(frozen=True)
class GroupVocabulary:
    """The run's distinct group tuples, strictly sorted, so a tuple's index ignores record order."""

    tuples: tuple[GroupTuple, ...]
    _index: dict[GroupTuple, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for t in self.tuples:
            if not isinstance(t, GroupTuple):
                raise TypeError(f"GroupVocabulary holds GroupTuple, got {type(t).__name__}")
            if t.field_strength_t is not None and math.isnan(t.field_strength_t):
                raise GroupLabelError(f"field strength NaN in {t}")
        keys = [_sort_key(t) for t in self.tuples]
        if any(a >= b for a, b in pairwise(keys)):
            raise ValueError("GroupVocabulary.tuples must be strictly sorted; use from_tuples")
        # A plain dict, not a mappingproxy, so the vocabulary pickles and deep-copies.
        object.__setattr__(self, "_index", {t: i for i, t in enumerate(self.tuples)})

    @classmethod
    def from_tuples(cls, tuples: Iterable[GroupTuple]) -> GroupVocabulary:
        """Deduplicate and sort ``tuples``; the result does not depend on their order."""
        return cls(tuple(sorted(set(tuples), key=_sort_key)))

    def __len__(self) -> int:
        return len(self.tuples)

    def index_of(self, t: GroupTuple) -> int:
        """Position of ``t``, or :data:`OUT_OF_VOCABULARY` (-1) when the run never saw it."""
        return self._index.get(t, OUT_OF_VOCABULARY)


_AXES: tuple[GroupAxis, ...] = tuple(GroupAxis)
_POSITION: dict[GroupAxis, int] = {a: i for i, a in enumerate(_AXES)}
_SOURCE_PARTS: dict[GroupAxis, tuple[tuple[str, ...], ...]] = {
    a: tuple(tuple(k.split(".")) for k in keys) for a, keys in AXIS_SOURCES.items()
}


def _read(record: Mapping[str, Any], parts: tuple[str, ...]) -> Any:
    node: Any = record
    for part in parts:
        if not isinstance(node, dict | MappingProxyType) or part not in node:
            return None
        node = node[part]
    return node


def require_group_tuple(
    record: Mapping[str, Any],
    axes: Sequence[GroupAxis],
    constants: Mapping[str, Any],
    *,
    site_file_name_pattern: str | None = None,
) -> GroupTuple:
    """Resolve ``record`` to its :class:`GroupTuple` (SPEC-LIFECYCLE-001 D12).

    Each axis in ``axes`` reads its :data:`AXIS_SOURCES` key, else ``constants[axis]``; an axis
    that resolves to neither raises :class:`GroupLabelError` naming the record (``primary_path``,
    else ``file_id``) and the axis. Axes not in ``axes`` stay ``None``, so the group is exactly
    what the config declares. Labels go through ``coerce_group_label``: a field strength must be
    a positive finite number (``'3T'`` raises), every other axis a non-empty string.

    Cost: host-side, once per record at loader build; a few dict lookups.
    """
    values: list[Any] = [None] * len(_AXES)
    for axis in axes:
        axis = GroupAxis(axis)
        if axis is GroupAxis.SITE:
            try:
                raw = site_group_label(record, constants.get("site"), site_file_name_pattern)
            except ValueError as exc:
                raise GroupLabelError(str(exc)) from None
        else:
            raw = next(
                (v for p in _SOURCE_PARTS[axis] if (v := _read(record, p)) not in ("", None)), None
            )
            raw = constants.get(axis.value) if raw is None else raw
        if raw is None:
            sources = ", ".join(AXIS_SOURCES[axis]) or "no record key"
            raise GroupLabelError(
                f"record {record_name(record)!r} has no {axis.value!r} group label: the axis "
                f"reads {sources} and data.groups.constants gives no {axis.value!r}"
            )
        try:
            values[_POSITION[axis]] = coerce_group_label(axis, raw)
        except ValueError as exc:
            raise GroupLabelError(f"record {record_name(record)!r}: {exc}") from None
    return GroupTuple._make(values)


def build_group_vocabulary(
    records: Iterable[Mapping[str, Any]],
    axes: Sequence[GroupAxis],
    constants: Mapping[str, Any],
    *,
    site_file_name_pattern: str | None = None,
) -> GroupVocabulary:
    """The vocabulary over ``records`` (train and validation), via :func:`require_group_tuple`.

    SPEC-LIFECYCLE-001 D12. Raises on the first record that lacks a required axis.

    Cost: host-side, once per run; O(records).
    """
    kw = {"site_file_name_pattern": site_file_name_pattern}
    return GroupVocabulary.from_tuples(
        require_group_tuple(r, axes, constants, **kw) for r in records
    )


def group_indices_by_path(
    records: Sequence[Mapping[str, Any]],
    paths: Sequence[str | Path],
    vocabulary: GroupVocabulary,
    axes: Sequence[GroupAxis],
    constants: Mapping[str, Any],
    *,
    site_file_name_pattern: str | None = None,
) -> dict[str, int]:
    """``{path: group_index}`` for the record paths and their staged copies (same order).

    SPEC-LIFECYCLE-001 D12. Keyed like ``vendor_ids_by_path``: ``record["primary_path"]`` and
    the staged path both map to the index. A tuple outside ``vocabulary`` maps to
    :data:`OUT_OF_VOCABULARY`. A path given two different indices raises.

    Cost: host-side, once per loader build; O(records).
    """
    if len(records) != len(paths):
        raise ValueError(f"{len(records)} records but {len(paths)} paths")
    out: dict[str, int] = {}
    for record, path in zip(records, paths, strict=True):
        kw = {"site_file_name_pattern": site_file_name_pattern}
        gid = vocabulary.index_of(require_group_tuple(record, axes, constants, **kw))
        for key in (str(record["primary_path"]), str(path)):
            if out.setdefault(key, gid) != gid:
                raise GroupLabelError(f"{key} resolves to group {out[key]} and to group {gid}")
    return out


class GroupTaggedDataset(Dataset):
    """Adds ``group_index`` (0-dim ``torch.long``) to each item from its ``source_path``.

    ``sample_paths`` maps one record of the live ``index`` to every path ``__getitem__`` may
    serve, so :meth:`group_indices` needs no decode; ``group_vocabulary`` is the run's.
    """

    def __init__(
        self,
        dataset: Dataset,
        group_index_by_path: Mapping[str, int],
        *,
        group_vocabulary: GroupVocabulary | None = None,
        sample_paths: Callable[[Mapping[str, Any]], Sequence[str]] | None = None,
    ) -> None:
        self.dataset, self.group_index_by_path = dataset, dict(group_index_by_path)
        self.group_vocabulary, self.sample_paths = group_vocabulary, sample_paths

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    @property
    def index(self) -> Any:
        return self.dataset.index  # type: ignore[attr-defined]

    @index.setter
    def index(self, value: Any) -> None:
        # The queue's patch filter prunes ``index`` in place; the write must reach the records.
        self.dataset.index = value  # type: ignore[attr-defined]

    def served_items(self, order: list[int]) -> tuple[Any, list[int]]:
        return self.dataset, order

    def _index_of(self, path: str) -> int:
        try:
            return self.group_index_by_path[path]
        except KeyError:
            raise KeyError(f"no group for {path}; it is not in the split's manifest") from None

    def __getitem__(self, i: int) -> Any:
        """The wrapped item plus ``group_index``; an unmapped path raises ``KeyError`` (D12, O(1))."""
        item = self.dataset[i]
        item["group_index"] = torch.tensor(
            self._index_of(str(item["source_path"])), dtype=torch.long
        )
        return item

    def group_indices(self) -> torch.Tensor:
        """``[len(self)]`` int64 group indices from the live ``index``, no sample decoded.

        Raises ``TypeError`` without ``sample_paths``, ``KeyError`` for an unmapped path and
        :class:`GroupLabelError` when the paths one record may serve disagree.
        Cost: host-side, O(records), no decode; once per sampler build.
        """
        if self.sample_paths is None:
            raise TypeError(
                f"{type(self.dataset).__name__} was tagged without sample_paths, so its group "
                "indices cannot be read without decoding samples"
            )
        lookup = self._index_of
        out = []
        for record in self.index:
            first, *rest = (lookup(p) for p in self.sample_paths(record))
            if any(g != first for g in rest):
                raise GroupLabelError(
                    f"record {record_name(record)!r} may serve files of different groups"
                )
            out.append(first)
        return torch.tensor(out, dtype=torch.long)

    def __getattr__(self, name: str) -> Any:
        # Without this guard, unpickling in a DataLoader worker recurses before __init__ runs.
        if name in ("dataset", "group_index_by_path", "group_vocabulary", "sample_paths"):
            raise AttributeError(name)
        return getattr(self.dataset, name)
