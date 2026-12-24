"""``PhaseResidualTransform`` as a Rust stage (``transforms::project::phase_residual``).

The owner's ``avg_pool2d`` receives a 5-D tensor for every (4-D) image and raises; the stage
raises the same ``RuntimeError`` (owner defect, reproduced). The constructor's check runs in
Rust (``plane_project_check``) with the owner's message.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform


@register_transform(
    "phase_residual",
    randomness="none",
    placement="declared",
    produces=("phase_residual",),
)
class PhaseResidualTransform(NativeStage, Transform):
    _plane_stage = "PhaseResidualTransform"

    def __init__(
        self,
        kernel_size: int = 9,
        keys: Sequence[str] = ("input",),
        output_key: str = "phase_residual",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "PhaseResidualTransform",
            {"kernel_size": kernel_size, "keys": keys, "output_key": output_key},
        )
        self.kernel_size = int(kernel_size)
        self.keys = tuple(keys)
        self.output_key = output_key
