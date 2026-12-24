"""How much of a device patch queue is on the device at once, from the settings alone.

A fill serves at most ``max_length`` patches, its last volume leaves up to ``per_volume - 1`` for the
next fill, and a batch's volumes are all cut before its first patch is gathered. A gathered batch
is a second copy of its patches; the feed holds ``ahead`` of them, next to the one being gathered
and the one the training step holds. Nothing here depends on where in a pass the run started.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = ["QueueBound", "queue_bound"]

_MIB, _GIB = 2**20, 2**30


@dataclass(frozen=True)
class QueueBound:
    """``per_volume`` and ``fewest`` are the most and the fewest patches a volume gives."""

    max_length: int
    per_volume: int
    fewest: int
    batch_size: int
    ahead: int

    @property
    def held(self) -> int:
        """Cut patches waiting for their batch, those of the batch being gathered included."""
        return self.max_length + self.per_volume - 2 + self.batch_size

    @property
    def batches(self) -> int:
        """Gathered batches alive: ``ahead``, the one being gathered, the training step's."""
        return self.ahead + 2

    @property
    def patches(self) -> int:
        return self.held + self.batches * self.batch_size

    @property
    def volumes(self) -> int:
        """Raw volumes one batch first needs."""
        fills = -(-(self.batch_size - 1) // self.max_length) + 1
        return min(self.batch_size, fills * -(-self.max_length // self.fewest))

    def stamp(self) -> dict[str, int]:
        return {
            "max_patches_waiting": self.held,
            "max_batches": self.batches,
            "max_patches": self.patches,
            "max_volumes": self.volumes,
        }

    def misfit(self, *, free: int, patch: int, volume: int, cut: int, copied: int) -> str | None:
        """Why the device cannot hold the queue, and what would let it, or None. ``patch`` and
        ``volume`` are bytes, ``free`` what is left with ``cut`` patches and ``copied`` volumes
        there already."""

        def need(bound: QueueBound) -> int:
            volumes = max(0, bound.volumes - copied) * volume
            return max(0, bound.patches - cut) * patch + volumes

        if need(self) <= free:
            return None
        fits = [n for n in range(self.per_volume, self.max_length)
                if need(replace(self, max_length=n)) <= free]  # fmt: skip
        if fits:
            advice = f"data.modes.train.sampler.queue_length of at most {max(fits)}"
        else:
            advice = (
                "a smaller data.modes.train.sampler.queue_length with fewer samples_per_volume "
                f"(now {self.per_volume}), a smaller batch_size (now {self.batch_size}) or "
                f"data.loader.device_prefetch (now {self.ahead}), or a device with more memory"
            )
        return (
            f"its patch queue of queue_length {self.max_length} holds up to {self.patches} patches "
            f"of {patch / _MIB:.2f} MiB and {self.volumes} raw volumes of {volume / _MIB:.0f} MiB, "
            f"{need(self) / _GIB:.2f} GiB more than now with {free / _GIB:.2f} GiB free; "
            f"it fits with {advice}"
        )


def queue_bound(queue: Any, batch_size: int, ahead: int) -> QueueBound:
    """The bound of ``queue`` popped in batches of ``batch_size``, ``ahead`` of them ready."""
    counts = {int(queue._get_subject_num_samples(s)) for s in queue.subjects_dataset.dry_iter()}
    return QueueBound(
        int(queue.max_length), max(counts), max(1, min(counts)), int(batch_size), int(ahead)
    )
