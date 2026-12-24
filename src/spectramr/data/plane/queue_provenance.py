"""What the plane patch queue reports about how it was built, for the run's data provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spectramr.data.plane.loader_kwargs import NOT_APPLICABLE
from spectramr.data.plane.weighted_samplers import LabelSampler

if TYPE_CHECKING:
    from spectramr.data.plane.queue import Queue
    from spectramr.data.plane.samplers import PatchSampler

__all__ = ["queue_provenance", "sampler_args"]

_NO_WORKERS = "no subject workers (num_workers=0)"


def sampler_args(sampler: PatchSampler) -> dict[str, Any]:
    """The arguments a non-uniform patch sampler was built with, by the names the config uses."""
    name = getattr(sampler, "probability_map_name", None)
    if isinstance(sampler, LabelSampler):
        probabilities = sampler.label_probabilities_dict
        return {
            "label_name": name,
            "label_probabilities": None if probabilities is None else dict(probabilities),
        }
    return {} if name is None else {"probability_map": name}


def queue_provenance(queue: Queue) -> dict[str, Any]:
    """Sharding and build facts of a built queue."""
    prefetch = queue.subject_prefetch
    maps = None if queue.slice_maps is None else queue.slice_maps.provenance()
    device = queue.device_visits
    if maps is not None and device is not None:
        maps = {"estimated_on": "whole_volume", "reason": "the chain runs on the device"}
    return {
        "dp_rank": 0 if queue.share is None else queue.share.rank,
        "dp_world": 1 if queue.share is None else queue.share.world,
        "subjects_per_rank": queue.num_subjects,
        "start_background": queue.start_background,
        "queue_length": int(queue.max_length),
        "samples_per_volume": int(queue.samples_per_volume),
        "subject_prefetch": prefetch,
        "shuffle_subjects": bool(queue.shuffle_subjects),
        "shuffle_patches": bool(queue.shuffle_patches),
        "sampler": type(queue.sampler).__name__,
        "sampler_args": sampler_args(queue.sampler),
        "espirit_maps": maps,
        "device_bound": None if device is None else device.provenance(),
        "persistent_applied": False,
        "persistent_reason": _NO_WORKERS if queue.num_workers <= 0 else NOT_APPLICABLE,
        "prefetch_factor_applied": prefetch is not None,
        "prefetch_factor_reason": None if prefetch is not None else _NO_WORKERS,
    }
