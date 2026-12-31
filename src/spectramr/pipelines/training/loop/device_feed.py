"""The batch feed, the one place a loader batch is moved to the run device.

Depth 0 copies each batch on the current stream as it is drawn; depth > 0 copies ``depth`` batches
ahead on a side CUDA stream. Both go through ``spectramr_io``'s ``to_device``, which copies each
distinct storage once so keys over one buffer stay one device allocation, and both leave the
``HOST_KEYS`` a batch carries on the host.
"""

from __future__ import annotations

import dataclasses
import logging
import weakref
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.loader import DEFAULT_DEVICE_PREFETCH
from spectramr.core.device_backend import backend_for
from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.native_extension import extension_for
from spectramr.data.batch_types import HOST_KEYS, TrainingBatch
from spectramr.data.plane.device_batch import is_image
from spectramr.data.plane.device_chain import PARTS, WORK, served_batches
from spectramr.data.plane.device_checks import handed_over, settle
from spectramr.data.plane.mixed_loader import MixedPass
from spectramr.data.plane.open_passes import track_feed

logger = logging.getLogger(__name__)

# The caching allocator keeps one block pool per stream, so a fresh stream per pass grows
# reserved memory by a pool per epoch and per validation pass; each owner keeps one per knob.
_STREAMS: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_STREAMS_BY_ID: dict[int, dict[str, Any]] = {}
# Validation resolves its depth once per pass; the resolution is logged once per process.
_RESOLVED_LOGGED: set[tuple[str, str]] = set()

#: Leaves ``to_device`` copies or passes through. Any other top-level value bypasses it: moved here
#: through its own ``.to`` (a PyG ``Batch``), else carried as it is.
_PLAIN = (torch.Tensor, Mapping, list, tuple, str, bytes, int, float, complex, type(None))
_PLAIN += (np.ndarray, np.generic)
# A TrainingBatch (the validation row wrappers yield them) is fed as one mapping under these keys.
_FIELDS = ("input", "target", "mask", "coil_maps")
_FIELD = "\0field:"
_TEMPLATE = "\0batch"


def _replay(first: Any, rest: Iterator[Any]) -> Iterator[Any]:
    # A generator, so close() reaches the loader iterator through ``yield from``.
    yield first
    yield from rest


def _object_keys(batch: Any) -> frozenset[str]:
    """Top-level keys whose value is not a leaf ``to_device`` takes."""
    if not isinstance(batch, Mapping):
        return frozenset()
    return frozenset(k for k, v in batch.items() if not isinstance(v, _PLAIN))


def _flat(batch: Any) -> Any:
    """A ``TrainingBatch`` as one mapping (fields under ``_FIELD`` names, metadata as is), so one
    ``to_device`` call dedupes across fields and metadata and finds the host keys at the top."""
    if not isinstance(batch, TrainingBatch):
        return batch
    fields = {_FIELD + f: getattr(batch, f) for f in _FIELDS}
    return {**batch.metadata, **fields, _TEMPLATE: batch}


def _finish(moved: Any, keys: frozenset[str], device: torch.device) -> Any:
    """``moved`` with each object key moved through its own ``.to``, rebuilt as it arrived."""
    keys = keys & moved.keys() if isinstance(moved, Mapping) else keys
    if keys:
        moved = dict(moved)
        for k in keys:
            if callable(getattr(moved[k], "to", None)):
                moved[k] = moved[k].to(device, non_blocking=True)
    if not isinstance(moved, Mapping) or _TEMPLATE not in moved:
        return moved
    fields = {f: moved[_FIELD + f] for f in _FIELDS}
    metadata = {k: v for k, v in moved.items() if not str(k).startswith(_FIELD)}
    del metadata[_TEMPLATE]
    return dataclasses.replace(moved[_TEMPLATE], **fields, metadata=metadata)


def _close(iterator: Any) -> None:
    close = getattr(iterator, "close", None)
    if close is not None:
        close()


def _flattened(iterator: Iterator[Any]) -> Iterator[Any]:
    try:
        for batch in iterator:
            yield _flat(batch)
    finally:
        _close(iterator)


def _finished(feed: Iterator[Any], keys: frozenset[str], device: torch.device) -> Iterator[Any]:
    try:
        for batch in feed:
            batch = handed_over(batch)
            settle()
            yield _finish(batch, keys, device)
        settle(block=True)
    finally:
        _close(feed)


def _transformed(moved: Any, host: Any) -> Any:
    """``moved`` with its transform chain run, when the loader left the chain to the device."""
    if not isinstance(host, Mapping) or WORK not in host:
        return moved
    return host[WORK].finish(moved, host)


def _blocking(iterator: Iterator[Any], device: torch.device) -> Iterator[Any]:
    """Each batch copied to ``device`` on the current stream as it is drawn."""
    to_device = extension_for("the batch feed", ("to_device",)).to_device
    try:
        for batch in iterator:
            flat = _flat(batch)
            keys = _object_keys(flat)
            host = HOST_KEYS & flat.keys() if isinstance(flat, Mapping) else frozenset()
            moved = _transformed(to_device(flat, device, True, None, host | keys), flat)
            moved = handed_over(moved)
            settle()
            yield _finish(moved, keys, device)
            del batch, flat, moved  # before the next copy, so one whole volume is held, not two
        settle(block=True)
    finally:
        _close(iterator)


def _volumes(raw: Mapping[str, Any]) -> bool:
    """Whether a raw batch of a device chain holds images of more than one slice."""
    images = (v for part in raw[PARTS] for v in part.values() if is_image(v))
    return any(v["data"].shape[-1] > 1 for v in images)


def resolve_feed_depth(block: Any, device: Any, knob: str) -> int:
    """The depth the feed runs at: ``block.device_prefetch``, or 0 for an unset knob off CUDA.

    The one place a default depth meets a device that cannot prefetch (CPU, which only the
    user can dictate, or MPS). ``block`` is the knob's loader block, ``None`` when the config
    has none; a block that does not record which fields were set counts as set.
    """
    depth = DEFAULT_DEVICE_PREFETCH if block is None else block.device_prefetch
    explicit = block is not None and "device_prefetch" in getattr(
        block, "model_fields_set", {"device_prefetch"}
    )
    kind = torch.device(device).type
    if depth and not explicit and kind != CudaBackend.device_type:
        if (knob, kind) in _RESOLVED_LOGGED:
            return 0
        _RESOLVED_LOGGED.add((knob, kind))
        logger.info(
            "[FEED] %s is unset; its default %d overlaps CUDA copies only, so this %s run "
            "copies each batch as it is drawn (depth 0).",
            knob,
            depth,
            kind,
        )
        return 0
    return depth


def feed_stream(owner: Any, knob: str, device: Any) -> Any:
    """The side stream ``owner``'s ``knob`` feed copies on, built on first use and then reused."""
    try:
        streams = _STREAMS.setdefault(owner, {})
    except TypeError:
        # Not weak-referenceable (a namespace stand-in): held by id, strongly.
        streams = _STREAMS_BY_ID.setdefault(id(owner), {})
    stream = streams.get(knob)
    if stream is None:
        stream = streams[knob] = backend_for(device).new_stream(device)
    return stream


def open_feed(
    iterator: Any,
    device: Any,
    depth: int,
    previous: Any = None,
    knob: str = "data.loader.device_prefetch",
    owner: Any = None,
    volumes_ahead: bool = True,
) -> Iterator[Any]:
    """The batches of ``iterator`` (an iterable is opened here) on ``device``.

    A loader whose transform chain runs on the device (``data/plane/device_chain.py``) serves raw
    batches here, and the chain runs right after each copy, on the stream of the copy.

    ``previous`` (the last epoch's feed) is closed first. At depth 0 each batch is copied when it
    is drawn. At depth > 0 the copies run ``depth`` ahead on ``owner``'s side stream for ``knob``
    (``feed_stream``); the first batch is read alone to keep only the ``HOST_KEYS`` that batch
    carries on the host, since the prefetcher raises on a host key the batch lacks. Nothing is
    read before the first ``next``.
    ``volumes_ahead=False`` runs a device chain's whole volumes one at a time at any depth: a
    consumer that scores a volume slice by slice gains nothing from the next one, and a raw
    multi-coil volume is gigabytes. The chain's stamp records it.
    The sides of a mixed run's epoch (``MixedPass``) differ in keys and chain, so each gets a feed
    of its own, ``depth`` ahead on its own stream, and the batches are ordered after the copy.
    """
    _close(previous)
    device = torch.device(device)
    if isinstance(iterator, MixedPass):
        feeds = {
            side: open_feed(batches, device, depth, None, f"{knob}[{side}]", owner, volumes_ahead)
            for side, batches in iterator.sides.items()
        }
        return _Feed(iterator.interleave(feeds), iterator)
    iterator = served_batches(iterator)
    if depth == 0:
        return _Feed(_blocking(iterator, device), iterator)
    if device.type != CudaBackend.device_type:
        raise ValueError(
            f"{knob}={depth} overlaps CUDA copies but the run device is "
            f"{device}; set it to 0 or run on a CUDA device."
        )
    if owner is None:
        raise ValueError(f"{knob}={depth} needs the feed's owner to hold its side stream.")
    return _Feed(_prefetching(iterator, device, depth, knob, owner, volumes_ahead), iterator)


def _prefetching(
    iterator: Iterator[Any], device: Any, depth: int, knob: str, owner: Any, volumes_ahead: bool
) -> Iterator[Any]:
    """The batches of ``iterator``, ``depth`` of them on their way to ``device`` ahead of use."""
    try:
        first = next(iterator)
    except StopIteration:
        return
    flat = _flat(first)
    host_keys = HOST_KEYS & flat.keys() if isinstance(flat, Mapping) else frozenset()
    objects = _object_keys(flat)
    ext = extension_for(f"{knob} > 0", ("DevicePrefetcher",))
    chained = isinstance(flat, Mapping) and WORK in flat
    if chained and not volumes_ahead and _volumes(flat):
        stamp = flat[WORK].chain.stamp
        if "device_prefetch" not in stamp:
            logger.info("[FEED] %s=%d: whole volumes are fed one at a time.", knob, depth)
        stamp["device_prefetch"] = 0
        yield from _blocking(_replay(first, iterator), device)
        return
    feed = iter(
        ext.DevicePrefetcher(
            _flattened(_replay(first, iterator)),
            device,
            depth,
            stream=feed_stream(owner, knob, device),
            host_keys=host_keys | objects,
            # A queue's refill waits for whole volumes, so the pull has a thread of its own.
            **({"on_device": _transformed, "background": True} if chained else {}),
        )
    )
    yield from _finished(feed, objects, device)


class _Feed:
    """The feed of ``source``. Closed before its first batch it has read nothing of ``source``."""

    def __init__(self, batches: Iterator[Any], source: Any) -> None:
        self._batches, self._source = batches, source
        track_feed(self)

    def __iter__(self) -> _Feed:
        return self

    def __next__(self) -> Any:
        return next(self._batches)

    def close(self) -> None:
        _close(self._batches)
        _close(self._source)
