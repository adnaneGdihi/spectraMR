"""``StampAcquiredExtent`` and ``RefuseSpatialAugmentationOfPaddedSlice`` as Rust stages
(``transforms::project::bookkeeping``)."""

from __future__ import annotations

from spectramr.data.plane.transform import NativeStage, Transform


class StampAcquiredExtent(NativeStage, Transform):
    """Record the subject's grid as the acquisition: offset 0, native size = its shape."""

    _plane_stage = "StampAcquiredExtent"


class RefuseSpatialAugmentationOfPaddedSlice(NativeStage, Transform):
    """Raise when a spatial augmentation ran on a zero-padded slice."""

    _plane_stage = "RefuseSpatialAugmentationOfPaddedSlice"
