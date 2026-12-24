"""``PhysicsSynchronization`` as a Rust stage (``transforms::project::sync``).

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. The
k-space agrees with the owner's ``fft2c`` to rounding.
"""

from __future__ import annotations

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common import stage_records


class PhysicsSynchronization(NativeStage, Transform):
    _plane_stage = "PhysicsSynchronization"

    def __init__(self, *, source_key: str, kspace_key: str = "kspace", fft_norm: str = "ortho"):
        super().__init__()
        native.plane_project_check(
            "PhysicsSynchronization",
            {"source_key": source_key, "kspace_key": kspace_key, "fft_norm": fft_norm},
        )
        self.fft_norm = fft_norm
        self.source_key = source_key
        self.kspace_key = kspace_key

    applied_record = stage_records.physics_sync_record
