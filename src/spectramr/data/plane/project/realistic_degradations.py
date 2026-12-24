"""``RandomB0Distortion`` as a Rust stage (``transforms::project::b0_distortion``).

The owner draws the field's normals and its strength from torch's global generator; here they come
from the stage's stream in the active ``draw_scope``, equal in distribution only. Given the
owner's field (replayed as ``RandomB0Distortion.field``) the warp is bitwise; given its normals
and strength (``.noise`` with ``.u``) the field agrees to the rounding of its mean and std.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.transform import NativeStage, Transform

__all__ = ["RandomB0Distortion"]


class RandomB0Distortion(NativeStage, Transform):
    _plane_stage = "RandomB0Distortion"

    def __init__(
        self,
        max_displacement: float = 2.0,
        p: float = 0.5,
        field_strength: float = 3.0,
        **kwargs: Any,
    ):
        super().__init__(p=p, **kwargs)
        self.max_displacement = max_displacement
        # The owner's simulator keeps it; `generate_smooth_b0` does not read it.
        self.field_strength = field_strength
