"""``AcquiredMeasurement`` as a Rust stage (``transforms::project::acquired``).

The constructor's check runs in Rust (``plane_project_check``) with the owner's message.
"""

from __future__ import annotations

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common import stage_records


class AcquiredMeasurement(NativeStage, Transform):
    _plane_stage = "AcquiredMeasurement"

    def __init__(self, phase_encode_axis: int | None, **kwargs) -> None:
        super().__init__(**kwargs)
        native.plane_project_check("AcquiredMeasurement", {"phase_encode_axis": phase_encode_axis})
        self.phase_encode_axis = phase_encode_axis
        self.args_names = ["phase_encode_axis"]

    applied_record = stage_records.acquired_measurement_record
