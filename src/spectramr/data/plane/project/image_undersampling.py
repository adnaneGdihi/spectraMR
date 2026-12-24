"""``RetrospectiveImageUndersampling`` as a Rust stage (``transforms::project::undersample``).

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. Every
``MaskType`` is built natively (``transforms::project::mask_gen``), fixed per shape as the
owner's. The types that draw nothing (equispaced, peripheral, radial, spiral) are the owner's
mask; the random ones draw from a Philox stream of seed 42 instead of NumPy's MT19937 (or
torch's global generator for ``sle_kappa``), equal in distribution only.
"""

from __future__ import annotations

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.infrastructure.physics.sampling import MaskType


class RetrospectiveImageUndersampling(NativeStage, Transform):
    _plane_stage = "RetrospectiveImageUndersampling"

    def __init__(
        self,
        acceleration: float = 4.0,
        center_fraction: float = 0.08,
        mask_type: str | MaskType = MaskType.CARTESIAN_LINES,
        image_key: str = "input",
        target_key: str = "target",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "RetrospectiveImageUndersampling",
            {
                "acceleration": acceleration,
                "center_fraction": center_fraction,
                "mask_type": getattr(mask_type, "value", mask_type),
                "image_key": image_key,
                "target_key": target_key,
            },
        )
        self.acceleration = float(acceleration)
        self.center_fraction = float(center_fraction)
        self.mask_type = MaskType(mask_type) if isinstance(mask_type, str) else mask_type
        self.image_key = image_key
        self.target_key = target_key

    def _plane_options(self) -> dict[str, object]:
        return {
            "acceleration": self.acceleration,
            "center_fraction": self.center_fraction,
            "mask_type": self.mask_type.value,
            "image_key": self.image_key,
        }
