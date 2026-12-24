"""What one data pipeline build resolves before its datasets, and the predicates that read it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.data.builders.loader_plan import LoaderPlan


def _self_indexed_dataset_types() -> frozenset[str]:
    """Dataset types that build their OWN index and must skip the pre-split.

    Derived from the dataset registry (``DatasetCreator.indexed``) rather than
    restated. The hand-written frozenset this replaced named 5 of the 12
    self-indexed types, and its own comment asked the next editor to "keep this
    in sync with ``DatasetInstantiator``" -- a manual sync that never happened.

    The 7 missing types were not merely running redundant work. A type absent
    here falls through to ``ManifestLoader.load_index``, which needs a manifest
    v1; on an arm carrying no ``index_path`` that raises before the arm's
    own creator is ever called, so the type is unusable. That is what the
    ``oracle_bssfp`` note recorded -- it raised at ``_build_on_the_fly_index``
    (F4 smoke 2026-06-16), was added to the list, and the other 7 were left.

    A function, not a module constant: ``dataset_instantiator`` populates the
    registry at import and this module imports it lazily inside
    ``build_dataloaders``, so a module-level comprehension would evaluate
    against an empty dict and silently restore the drift it exists to remove.
    """
    from spectramr.data.builders.dataset_instantiator import self_indexed_dataset_types

    return self_indexed_dataset_types()


def _slice_records_fill_patch(data_config, train_ds, queue_config) -> bool:
    """Whether a ``tio.Queue`` over slice-level M4Raw records would only re-serve each record.

    One uniform patch per depth-1 record, as large as the slice, is the record itself, so the
    queue adds nothing but a synchronous refill every ``queue_length`` samples that leaves
    the GPU idle for the whole decode (measured 130-270 s per 100 slices on the cluster).
    """
    if (
        getattr(data_config, "dataset_type", None) != "m4raw"
        or not getattr(data_config, "slice_level_records", False)
        or queue_config.sampler_type != "uniform"
        or queue_config.samples_per_volume != 1
    ):
        return False
    index = getattr(train_ds, "index", None)
    patch = tuple(queue_config.patch_size[:2])
    return (
        isinstance(index, list)
        and bool(index)
        and all(
            isinstance(r, dict) and r.get("shape") and tuple(r["shape"][-2:]) == patch
            for r in index
        )
    )


@dataclass
class _Build:
    """What one build resolved before its datasets: shared by the owner and the plane entry."""

    sides: Any
    config: Any
    data_config: Any
    plan: LoaderPlan
    precision_stamp: Any
    train_index: list
    val_index: list
    pre_split: bool
    stamps: dict
    torchio_config: Any
