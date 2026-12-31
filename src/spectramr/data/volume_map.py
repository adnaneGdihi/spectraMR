"""Forward a wrapped dataset's volume mapping through an index-preserving wrapper.

``VolumeBlockedSliceSampler`` reads ``_index_map``, ``_max_resident_volumes`` and
``container_volume_paths()`` from the dataset it is given. A wrapper whose sample ``i``
is the inner dataset's sample ``i`` inherits all three by delegation. A wrapper that
reindexes its samples must not use this mixin: its positions would no longer match the
map.
"""

from __future__ import annotations

from typing import Any


class ForwardsVolumeMap:
    """Mixin for an index-preserving wrapper that stores its base as ``self.inner``."""

    inner: Any

    @property
    def _index_map(self) -> Any:
        return self.inner._index_map

    @property
    def _max_resident_volumes(self) -> int:
        return self.inner._max_resident_volumes

    def served_items(self, order: list[int]) -> tuple[Any, list[int]]:
        return self.inner, order

    @property
    def container_volume_paths(self) -> Any:
        """The inner method itself: a wrapper over a dataset without one does not claim one."""
        return self.inner.container_volume_paths
