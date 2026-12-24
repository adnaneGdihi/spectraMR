"""``EnsureSpatialConsistency`` and ``SmartGeometricStandardization`` as Rust stages
(``transforms::project::{bookkeeping, smart_geometric}``).
"""

from __future__ import annotations

import operator

import numpy as np

from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.spatial_args import _IDENTITY_AFFINE


class EnsureSpatialConsistency(Transform):
    """Every image becomes a new image of its class over the same data with one affine."""

    # New images share their tensors, so a copying call takes the deep copy (no
    # _plane_native_apply).
    _plane_stage = "EnsureSpatialConsistency"

    def __init__(self, reference_affine: np.ndarray = None):
        super().__init__()
        self.reference_affine = (
            reference_affine if reference_affine is not None else _IDENTITY_AFFINE
        )

    def _plane_options(self) -> dict[str, object]:
        return {"reference_affine": np.ascontiguousarray(self.reference_affine, dtype=np.float64)}

    def apply_transform(self, subject: Subject) -> Subject:
        return native.plane_stage_apply(self, subject)


class SmartGeometricStandardization(NativeStage, Transform):
    """Resize square images to ``target_shape`` (bilinear; nearest for a ``LabelMap``), centre
    pad and crop the others; the affine is kept, as the owner's."""

    _plane_stage = "SmartGeometricStandardization"

    def __init__(self, target_shape=(320, 320)):
        super().__init__()
        self.target_shape = target_shape[:2]

    def _plane_options(self) -> dict[str, object]:
        return {"target_shape": tuple(operator.index(v) for v in self.target_shape)}
