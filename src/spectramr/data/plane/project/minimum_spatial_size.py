"""``_EnsureMinimumSpatialSize`` as a Rust stage (``transforms::project::layout``)."""

from __future__ import annotations

import operator

from spectramr.data.plane.transform import NativeStage, Transform


class _EnsureMinimumSpatialSize(NativeStage, Transform):
    _plane_stage = "_EnsureMinimumSpatialSize"

    def __init__(self, min_spatial_size: tuple[int, ...]):
        super().__init__()
        if len(min_spatial_size) == 2:
            self.min_size = (*min_spatial_size, 1)
        else:
            self.min_size = tuple(min_spatial_size[:3])

    def _plane_options(self) -> dict[str, object]:
        return {"min_size": tuple(operator.index(v) for v in self.min_size)}
