"""``KeptMeasurementCheck`` as a Rust stage (``transforms::project::kept``). A guard: the owner's checks and messages, no change to
the subject. ``attach_store_maps`` reads the coil-map store and stays with the dataset.
"""

from __future__ import annotations

from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common import stage_records


class KeptMeasurementCheck(NativeStage, Transform):
    _plane_stage = "KeptMeasurementCheck"

    applied_record = stage_records.kept_measurement_record
