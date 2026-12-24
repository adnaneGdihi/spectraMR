"""Wrap a route's train and validation datasets with ``group_index`` (SPEC-LIFECYCLE-001 D12).

:func:`tag_splits_with_groups` is the one place a route applies ``data.groups``: it builds the
run's vocabulary once over train and validation records and wraps both splits in
:class:`~spectramr.data.splits.group_labels.GroupTaggedDataset`. At the default (no required axis) it
returns the datasets unchanged. A route passes the function that names, for one record of its
dataset's ``index``, every file ``__getitem__`` may serve, so group indices can be read
without decoding a sample.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torch.utils.data import Dataset

from spectramr.data.splits.group_labels import (
    GroupTaggedDataset,
    GroupVocabulary,
    build_group_vocabulary,
    group_indices_by_path,
)

__all__ = [
    "declared_group_vocabulary",
    "groups_provenance",
    "m4raw_sample_paths",
    "tag_splits_with_groups",
    "universal_sample_paths",
]

SamplePaths = Callable[[Mapping[str, Any]], Sequence[str]]


def universal_sample_paths(record: Mapping[str, Any]) -> tuple[str, ...]:
    """``UniversalMRIDataset``: one record, one file (``source_path`` is its ``primary_path``)."""
    return (str(record["primary_path"]),)


def m4raw_sample_paths(record: Mapping[str, Any]) -> tuple[str, ...]:
    """``M4RawRepetitionDataset``: any repetition of a single-contrast group, else the first target."""
    if "paths" in record:
        return tuple(str(p) for p in record["paths"])
    return (str(record["target"][0]),)


def tag_splits_with_groups(
    groups: Any,
    train_ds: Dataset | None,
    val_ds: Dataset | None,
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    sample_paths: SamplePaths,
    *,
    site_file_name_pattern: str | None = None,
) -> tuple[Dataset | None, Dataset | None]:
    """Both splits wrapped with ``group_index`` under ``groups`` (``data.groups``), or unchanged.

    An unbuilt split (``None``) stays ``None``; its records still join the vocabulary and are
    still placed, so a one-sided build tags and refuses exactly what a two-sided one does.

    ``*_records`` are the records the datasets were built from, with ``primary_path`` pointing
    at the file a sample serves (after staging). Every sample's index is resolved once here, so
    a record the vocabulary cannot place raises at build, not in a worker.

    Cost: host-side, once per loader build; O(records), no decode.
    """
    axes = tuple(groups.required_axes)
    if not axes:
        return train_ds, val_ds
    constants = dict(groups.constants)
    kw = {"site_file_name_pattern": site_file_name_pattern}
    vocabulary = build_group_vocabulary([*train_records, *val_records], axes, constants, **kw)

    def wrap(
        ds: Dataset | None, records: Sequence[Mapping[str, Any]]
    ) -> GroupTaggedDataset | None:
        # The records are already staged, so each served path is the record's primary_path.
        paths = [r["primary_path"] for r in records]
        by_path = group_indices_by_path(records, paths, vocabulary, axes, constants, **kw)
        if ds is None:
            return None
        tagged = GroupTaggedDataset(
            ds, by_path, group_vocabulary=vocabulary, sample_paths=sample_paths
        )
        tagged.group_indices()
        return tagged

    return wrap(train_ds, train_records), wrap(val_ds, val_records)


def declared_group_vocabulary(
    data_config: Any, train_ds: Any, val_ds: Any
) -> GroupVocabulary | None:
    """The vocabulary the built splits were tagged with, ``None`` when no axis is required.

    Raises when ``data.groups.required_axes`` is declared but the route did not tag every
    built split (a ``None`` split was not built) with one vocabulary: the knob would otherwise
    be silently inert on that route.
    """
    if not data_config.groups.required_axes:
        return None
    built = [ds for ds in (train_ds, val_ds) if ds is not None]
    tagged = bool(built) and all(isinstance(ds, GroupTaggedDataset) for ds in built)
    vocab = built[0].group_vocabulary if tagged else None
    if vocab is None or any(ds.group_vocabulary is not vocab for ds in built):
        raise ValueError(
            f"data.groups.required_axes is applied only on the m4raw and fastMRI k-space "
            f"(UniversalMRIDataset) routes; dataset_type {data_config.dataset_type!r} builds "
            "no group labels, so the declared axes would be ignored. Remove data.groups or "
            "use one of those routes."
        )
    return vocab


def groups_provenance(groups: Any, vocabulary: GroupVocabulary) -> dict[str, Any]:
    """The JSON form of the run's groups for ``split_provenance["groups"]``."""
    return {
        "required_axes": [a.value for a in groups.required_axes],
        "constants": {a.value: v for a, v in groups.constants.items()},
        "num_groups": len(vocabulary),
        "tuples": [list(t) for t in vocabulary.tuples],
    }
