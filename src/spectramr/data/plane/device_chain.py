"""A loader's transform chain on the run device: where it runs, and how one batch goes through it.

``place_chain`` (``device_placement.py``) decides from the walked chain and the config, before a
dataset exists. ``mount_chain`` adds what only the built loader shows (route, dataset) and puts a
:class:`DeviceChain` on it. ``served_batches(loader)`` then yields raw batches carrying their
:class:`ChainWork`, and the device feed (``pipelines/training/loop/device_feed.py``) runs the work
right after the copy. A coil head the dataset's source applies to every item (``dataset_views``)
runs as the first stage there, and the workers serve every coil. Iterating the loader itself still gives the host chain's batches.
Equivalence: the host chain's batch, within each stage's declared device bound. Peak memory: the
chain's working set on the device, no host copy. A batch the device refuses once the run is going
is made by the host chain with the same draws, warned about once and counted in the stamp.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from spectramr.core.device_backend import backend_for
from spectramr.core.native_extension import extension_submodule
from spectramr.data.batch_types import HOST_KEYS
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.dataset_views import with_transform, without_coil_head
from spectramr.data.plane.device_batch import PARTS, WORK, DeviceCollate, is_image
from spectramr.data.plane.device_checks import FinishedBatch, check_batch, take_status
from spectramr.data.plane.device_placement import NEEDS, USER, ChainPlacement
from spectramr.data.plane.device_probe import refused_item
from spectramr.data.plane.device_queue import DeviceQueue, queue_refusal
from spectramr.data.plane.device_steps import is_torch_step, run_with_steps
from spectramr.data.plane.image_names import MetadataHead
from spectramr.data.plane.mixed_loader import MixedLoader
from spectramr.data.precision import active_precision

logger = logging.getLogger(__name__)

__all__ = [
    "PARTS",
    "WORK",
    "ChainWork",
    "DeviceChain",
    "chain_on_device",
    "mount_chain",
    "served_batches",
]


def _indexed(device: Any) -> torch.device:
    """``device`` with its index: a tensor on the run's ``cuda`` reports ``cuda:0``."""
    device = torch.device(device)
    if device.index is None and (backend := backend_for(device)).is_available():
        return backend.device()
    return device


def mount_chain(
    loader: Any, chain: Any, steps: Sequence[Any], placed: ChainPlacement, *, role: str,
    device: Any, route: str, ahead: int = 0,
) -> ChainPlacement:  # fmt: skip
    """Give ``loader`` its :class:`DeviceChain` when ``placed`` puts ``chain`` on ``device``; returns
    the placement that applies, which also covers the ``route`` and the dataset's class. ``ahead``
    is how many batches the feed holds ready, for the bound of a patch queue."""
    if not placed.on_device:
        return placed
    queue = loader.dataset if route == "queue" else None
    if queue is not None and (refusal := queue_refusal(queue)) is not None:
        return placed.refused(role, refusal)
    dataset = loader.dataset if queue is None else queue.subjects_dataset
    options = getattr(getattr(loader.collate_fn, "__self__", None), "options", None)
    if options is None:
        return placed.refused(role, "a meta-learning loader's task collate")
    head = [t for s in steps if s.placement is StagePlacement.METADATA for t in s.transforms]
    members = Compose(chain.transforms[len(head) :])
    view = with_transform(dataset, chain, MetadataHead(head) if head else None)
    if view is None:
        return placed.refused(role, f"the {type(dataset).__name__} dataset")
    collate = DeviceCollate(options, active_precision(), pin=loader.pin_memory)

    where = _indexed(device)

    def attempt(leaf: Any, item: Any) -> None:
        one = DeviceChain(Compose([leaf]), view, collate, where, placed)
        one.run_item(item, (0, 0, [0]), None)

    mounted = DeviceChain(members, view, collate, where, placed, role)
    ready = _with_coil_head(mounted, lambda chain, raw: refused_item(raw, chain, role, attempt))
    if isinstance(ready, str) or ready is None:
        if (refusal := refused_item(view, members, role, attempt)) is not None:
            return placed.refused(role, refusal)
        if ready is not None:
            mounted.keep_head_on_host(ready)
        ready = mounted
    loader.device_chain = ready
    if queue is not None:
        queue.device_visits = DeviceQueue(queue, loader.device_chain, loader.batch_size, ahead)
    logger.info("[data] the %s transform chain runs on %s", role, where)
    return placed


def _with_coil_head(
    mounted: DeviceChain, refused: Callable[[Any, Any], str | None]
) -> DeviceChain | str | None:
    """``mounted`` with its dataset's coil head as its first stage, or why the head stays in the
    workers; None when the dataset has none to move."""
    try:
        left = without_coil_head(mounted.view)
    except NotImplementedError as why:
        return str(why)
    if left is None:
        return None
    raw, head = left
    chain = Compose([head, *mounted.chain.transforms])
    if (refusal := refused(chain, raw)) is not None:
        return refusal
    return replace(mounted, chain=chain, view=raw, coil_head=head, combined=mounted)


@dataclass(frozen=True)
class DeviceChain:
    """``chain`` over the items of ``view`` (the dataset without it), run on ``device``."""

    chain: Any
    view: Any
    collate: DeviceCollate
    device: torch.device
    placement: ChainPlacement
    role: str = "train"
    #: What provenance and the run summary report; the refused batches are counted here as they
    #: happen, so one dict serves every rank share and every pass of the loader.
    stamp: dict[str, Any] = field(default_factory=dict)
    #: The dataset's coil head when it is the first stage here, and the chain without it, over the
    #: items the host head has combined.
    coil_head: Any = None
    combined: DeviceChain | None = None

    def __post_init__(self) -> None:
        self.stamp.update(self.placement.stamp(), host_batches=0)
        if self.coil_head is not None:
            self.stamp["coil_head"] = self.device.type

    def run(
        self,
        moved: Sequence[Mapping[str, Any]],
        host: Sequence[Mapping[str, Any]],
        key: tuple[int, int, Sequence[int]],
        on_stage: Any = None,
    ) -> FinishedBatch:
        """The finished batch of the parts ``moved`` (``host`` is what they were copied from); the
        draws are keyed by ``key``, ``(root, pass, samples)``, as the host items' scopes are."""
        try:
            out = self.collate.finish(self._chained(moved, host, key, on_stage))
        except BaseException:
            take_status(self.device)  # dropped with the batch, not left for the next one
            raise
        values = self.collate.options["validate_nans"]
        checks = check_batch(out, [str(s) for s in key[2]], self.device, values=values)
        return FinishedBatch(out, checks)

    def _chained(self, moved: Any, host: Any, key: Any, on_stage: Any) -> list[dict[str, Any]]:
        root, pass_index, samples = key
        parts, at = [], 0
        for part, source in zip(moved, host, strict=True):
            n = len(next(v for v in source.values() if is_image(v))["type"])
            scope = (root, pass_index, samples[at : at + n])
            parts.append(self.transformed(part, source, scope, on_stage))
            at += n
        return parts

    def transformed(self, part: Any, source: Any, key: tuple, on_stage: Any = None) -> Any:
        """The ``ChainBatch`` of one part; its ``draws`` are each item's draw counter after it."""
        ext = extension_submodule(USER, "gpu_chain", NEEDS)
        batch = ext.chain_input(part, source)
        batch.update({k: source[k] for k in HOST_KEYS if k in source})
        if any(map(is_torch_step, members := self.chain.transforms)):
            return run_with_steps(ext, members, batch, source, key, on_stage)
        scope = ext.PlaneKey(key[0], key[1], list(key[2]))
        return ext.run_chain(self.chain, batch, key=scope, on_stage=on_stage)

    def run_item(self, item: Any, key: tuple[int, int, Sequence[int]], on_stage: Any) -> None:
        """One dataset item through the chain, for a snapshot trace or the build's probe; the
        output and what its data checks found are dropped."""
        to_device = extension_submodule(USER, "transfer", ("to_device",)).to_device
        host = self.collate([item])
        try:
            self._chained(to_device(host, self.device, True), host, key, on_stage)
        finally:
            take_status(self.device)

    def refused_batch(self, reason: str) -> None:
        """Count a batch the host chain makes instead, with one warning per loader."""
        if not self.stamp["host_batches"]:
            self.stamp["host_batch_reason"] = reason
            logger.warning(
                "[data] the %s transform chain runs on the CPU for the batches %s refuses: %s. "
                "They are counted as host_batches in the run summary; this is logged once.",
                self.role, self.device, reason,
            )  # fmt: skip
        self.stamp["host_batches"] += 1

    def moved(self, batch: Mapping[str, Any], keep: frozenset[str] = HOST_KEYS) -> dict[str, Any]:
        """The host ``batch`` on the device, but for ``keep``. Waits for the copy: nothing downstream holds
        the host batch until it has landed."""
        to_device = extension_submodule(USER, "transfer", ("to_device",)).to_device
        return to_device(batch, self.device, False, None, keep & batch.keys())

    @property
    def kind(self) -> str:
        """The device type the chain runs on now."""
        return "cpu" if self.stamp["chain_device"].startswith("cpu") else self.device.type

    def leave_device(self, reason: str) -> None:
        """The whole chain runs on the host from here on: warned about, and stamped."""
        self.stamp.update(self.placement.refused(self.role, reason).stamp())
        if "coil_head" in self.stamp:
            self.stamp["coil_head"] = "cpu"

    def keep_head_on_host(self, reason: str) -> None:
        """The dataset applies its coil head in the workers; the chain stays where it is."""
        logger.warning("[data] the %s coil head runs on the CPU: %s", self.role, reason)
        self.stamp["coil_head"] = f"cpu ({reason})"

    @staticmethod
    def stage_tensors(images: Mapping[str, Any], *, batched: bool = False) -> dict[str, Any]:
        """The tensors of an item, or of row 0 of a chain's batch, by key."""
        out = {}
        for key, v in images.items():
            t = v["data"] if is_image(v) else v.data if hasattr(v, "affine") else v
            if isinstance(t, torch.Tensor) and (not batched or t.dim()):
                out[key] = t[0] if batched else t
        return out


def host_batch(loader: Any, key: tuple[int, int, Sequence[int]]) -> Any:
    """The batch ``iter(loader)`` gives for ``key``, ``(draw root, pass, samples)``, by the host
    chain on the calling thread: what the feed takes for a raw batch the device refuses."""
    root, pass_index, samples = key
    collate, slots = loader._host_collate()
    live = loader._item_pass(
        loader.dataset, collate, [list(samples)], pass_index, root, 0,
        pin=loader.pin_memory, slots=slots,
    )  # fmt: skip
    try:
        return next(live)
    finally:
        live.close()


@dataclass(frozen=True)
class ChainWork:
    """One raw batch's chain and draw key, carried by the batch to the feed."""

    chain: DeviceChain
    key: tuple[int, int, Sequence[int]]
    loader: Any

    def finish(self, moved: Mapping[str, Any], host: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return self.chain.run(moved[PARTS], host[PARTS], self.key)
        except NotImplementedError as refusal:
            self.chain.refused_batch(str(refusal))
        return self.chain.moved(host_batch(self.loader, self.key))


class RawPass:
    """The raw batches of a loader pass, each with its work; closing it closes the pass."""

    def __init__(self, live: Any, loader: Any, batches: list[list[int]], key: tuple) -> None:
        self._live, self._loader, self._key = live, loader, key
        self._samples = iter(batches)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        parts = next(self._live)
        key = (*self._key, next(self._samples))
        work = ChainWork(self._loader.device_chain, key, self._loader)
        return {PARTS: parts, WORK: work}

    def close(self) -> None:
        close = getattr(self._live, "close", None)
        if close is not None:
            close()


def chain_on_device(loader: Any) -> bool:
    """Whether ``loader`` leaves its transform chain to the device feed."""
    return isinstance(getattr(loader, "device_chain", None), DeviceChain)


def served_batches(loader: Any) -> Iterator[Any]:
    """A pass of ``loader`` for the device feed: raw batches when its chain runs on the device, the
    two sides of a mixed run's epoch, else ``iter(loader)``."""
    if chain_on_device(loader) or isinstance(loader, MixedLoader):
        return loader.device_pass()
    return iter(loader)
