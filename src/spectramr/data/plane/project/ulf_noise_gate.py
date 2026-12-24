"""``NoiseGateTransform`` as a Rust stage (``transforms::project::noise_gate``). The constructor's check runs in Rust with the owner's
message; integer images, which the owner lifts to float32, are refused on the plane."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.stage_constants import NOISE_GATE_MASK_VALUE, NOISE_GATE_PERCENTILE


class NoiseGateTransform(NativeStage, Transform):
    _plane_stage = "NoiseGateTransform"

    def __init__(
        self,
        keys: Sequence[str],
        threshold_percentile: float = NOISE_GATE_PERCENTILE,
        mask_value: float = NOISE_GATE_MASK_VALUE,
    ) -> None:
        super().__init__()
        native.plane_project_check(
            "NoiseGateTransform",
            {
                "keys": list(keys),
                "threshold_percentile": threshold_percentile,
                "mask_value": mask_value,
            },
        )
        self.keys = tuple(keys)
        self.threshold_percentile = threshold_percentile
        self.mask_value = mask_value
