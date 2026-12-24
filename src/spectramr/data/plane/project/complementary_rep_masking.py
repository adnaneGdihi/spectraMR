"""``ComplementaryRepMasking`` as a Rust stage (``transforms::project::rep_masking``).

``pattern`` resolves through the owner's ``resolve_pattern`` (the sampling-pattern registry), so
its refusals are the owner's; the other checks run in Rust with the owner's messages. Masks are
drawn from Philox streams keyed by ``seed``, ``file_id``, the slice and ``m1``/``m2`` (never the
pass), equal to the owner's CRC32/torch draws in distribution only.
"""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.rep_mask_patterns import CARTESIAN_1D, resolve_pattern


@register_transform(
    "complementary_rep_masking",
    randomness="per_sample_seeded",
    placement="declared",
    produces=("mask", "loss_mask", "measured_kspace"),
    requires=("input", "file_id"),
)
class ComplementaryRepMasking(NativeStage, Transform):
    _plane_stage = "ComplementaryRepMasking"

    def __init__(
        self,
        acceleration: float = 2.0,
        center_fraction: float = 0.08,
        mode: str = "independent",
        seed: int = 0,
        pattern: str = CARTESIAN_1D,
    ) -> None:
        super().__init__()
        self.pattern = resolve_pattern(pattern)
        native.plane_project_check(
            "ComplementaryRepMasking",
            {
                "acceleration": acceleration,
                "center_fraction": center_fraction,
                "mode": mode,
                "pattern": self.pattern,
            },
        )
        self.acceleration = float(acceleration)
        self.center_fraction = float(center_fraction)
        self.mode = mode
        self.seed = int(seed)
