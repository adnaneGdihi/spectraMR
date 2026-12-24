"""``CoordinateGridTransform`` as a Rust stage (``transforms::project::layout``)."""

from __future__ import annotations

from spectramr.config.schemas.data import CoordinateEmissionConfigSchema
from spectramr.data.plane.transform import NativeStage, Transform


class CoordinateGridTransform(NativeStage, Transform):
    _plane_stage = "CoordinateGridTransform"

    def __init__(self, config: CoordinateEmissionConfigSchema):
        super().__init__()
        self.config = config

    def _plane_options(self) -> dict[str, object]:
        c = self.config
        return {
            "enabled": c.enabled,
            "normalize": c.normalize,
            "include_batch_dim": c.include_batch_dim,
        }
