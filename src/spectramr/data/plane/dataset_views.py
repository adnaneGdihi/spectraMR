"""Views of a dataset for the device chain: its items before the transform chain, and before the
coil head its source applies (``rss``, ``rss_image``, ``flatten``, ...).

The dataset itself is not changed: the host chain, a patch-fit probe and any ``dataset[i]`` keep
the items they have. Equivalence: the raw view's item put through :class:`DeferredCoilHead` is the
view's item, bitwise on the host and within the stage's bound on the device. A raw item holds every
coil, so it is larger than the combined one by the reduction the head makes (none for ``flatten``).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import torch

from spectramr.core.native_extension import extension_for
from spectramr.data.plane.project.volume_step import outlined_chain
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.queue_guards import KeptSubjects

__all__ = [
    "CoilRecord",
    "DeferredCoilHead",
    "shape_view",
    "with_transform",
    "without_coil_head",
]


class CoilRecord(NamedTuple):
    """The snapshot record a dataset takes of its coil head: ``keys`` maps a label to an item key."""

    name: str
    keys: Mapping[str, str]
    params: Mapping[str, Any]


class DeferredCoilHead(NativeStage, Transform):
    """The coil head of a dataset as the chain's first stage, under the options of its source."""

    _plane_stage = "CoilCombineTransform"

    def __init__(self, options: Mapping[str, Any], record: CoilRecord | None = None) -> None:
        super().__init__()
        self.options, self.record = dict(options), record

    def _plane_options(self) -> dict[str, object]:
        return dict(self.options)


def _inside(dataset: Any, change: Callable[[Any], Any]) -> Any:
    """``dataset`` with ``change`` applied under its index wrappers; None where that gives None."""
    if type(dataset) is torch.utils.data.Subset:
        inner = _inside(dataset.dataset, change)
        return None if inner is None else torch.utils.data.Subset(inner, dataset.indices)
    if type(dataset) is KeptSubjects:
        inner = _inside(dataset.source, change)
        return None if inner is None else KeptSubjects(inner, dataset.kept)
    return change(dataset)


def with_transform(dataset: Any, chain: Any, transform: Any) -> Any:
    """A view of ``dataset`` whose items go through ``transform`` instead of ``chain``, or None when
    its class does not say the chain is the last thing an item goes through."""

    def change(one: Any) -> Any:
        if not vars(type(one)).get("_plane_transform_last") or one.transform is not chain:
            return None
        view = copy.copy(one)
        view.transform = transform
        return view

    return _inside(dataset, change)


def shape_view(dataset: Any) -> Any:
    """A view of ``dataset`` whose items have the shapes and grids of its own, without the fits of
    its volume steps; None when its chain holds none."""

    def change(one: Any) -> Any:
        if (chain := outlined_chain(getattr(one, "transform", None))) is None:
            return None
        view = copy.copy(one)
        view.transform = chain
        return view

    return _inside(dataset, change)


def without_coil_head(view: Any) -> tuple[Any, DeferredCoilHead] | None:
    """``view`` serving every coil, and the stage that combines them; None when its source has no
    coil head or it changes nothing. ``NotImplementedError`` names what needs the combined item."""
    ext = extension_for("the coil head on the run device", ("dataset_defer_coil_head",))
    heads: list[DeferredCoilHead] = []

    def change(one: Any) -> Any:
        core = getattr(one, "_core", None)
        left = ext.dataset_defer_coil_head(core) if isinstance(core, ext.DatasetIndex) else None
        if left is None:
            return None
        raw = copy.copy(one)
        raw._core, stage, options = left
        if stage != DeferredCoilHead._plane_stage:
            raise RuntimeError(f"spectramr_io left out {stage!r}, not a coil head")
        record = getattr(one, "coil_record", None)
        raw.coil_head = DeferredCoilHead(options, record() if record is not None else None)
        heads.append(raw.coil_head)
        return raw

    raw = _inside(view, change)
    return None if raw is None else (raw, heads[0])
