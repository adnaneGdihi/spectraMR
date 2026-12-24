"""``SliceProfileTransform`` as a Rust stage (``transforms::project::slice_profile``).

The profile convolution matches the owner's float32 ``conv1d`` to its rounding (allclose, not
bitwise); decimation and stamps are the owner's. The constructor's checks run in Rust
(``plane_project_check``) with the owner's messages.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform

__all__ = ["SliceProfileTransform"]


@register_transform(
    "slice_profile",
    randomness="none",
    placement="declared",
    produces=("slice_profile_ratio", "slice_profile_z_axis"),
    modifies=("input", "target"),
)
class SliceProfileTransform(NativeStage, Transform):
    _plane_stage = "SliceProfileTransform"

    def __init__(
        self,
        profile: str = "sinc_gauss",
        slice_thickness_mm: float = 4.0,
        kernel_length: int = 21,
        decimate: bool = True,
        z_axis: int = 3,
        keys: Sequence[str] = ("input", "target"),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "SliceProfileTransform",
            {
                "profile": profile,
                "slice_thickness_mm": slice_thickness_mm,
                "kernel_length": kernel_length,
            },
        )
        self.profile = profile
        self.slice_thickness_mm = slice_thickness_mm
        self.kernel_length = 33 if profile == "shinnar_le_roux" else kernel_length
        self.decimate = decimate
        self.z_axis = z_axis
        self.keys = tuple(keys)
