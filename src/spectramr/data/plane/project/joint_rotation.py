"""``JointKSpaceImageRotation`` as a Rust stage (``transforms::project::joint_rotation``); both validate the options through
``stage_common.stage_options``. The angle and the SE2 shift are drawn per sample from Philox streams
keyed as the owner's generator, so they match in distribution only; given the owner's element the
rotation agrees within the grid's rounding (float64 and complex128 computed in float32; float16
refused by name)."""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common.stage_options import joint_rotation_options

_OPTIONS = (
    "angle_distribution",
    "num_samples",
    "group",
    "max_shift_px",
    "seed",
    "run_seed",
    "include_keys",
)


@register_transform(
    "joint_rotation",
    randomness="train_only",
    placement="declared",
    modifies=("input", "target", "mri"),
)
class JointKSpaceImageRotation(NativeStage, Transform):
    _plane_stage = "JointKSpaceImageRotation"

    def __init__(
        self,
        angle_distribution: str = "uniform",
        num_samples: int = 8,
        group: str = "SO2",
        max_shift_px: int = 4,
        seed: int | None = None,
        run_seed: int | None = None,
        include_keys: tuple[str, ...] = ("input", "target", "mri"),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        declared = joint_rotation_options(
            angle_distribution, num_samples, group, max_shift_px, seed, run_seed, include_keys
        )
        for name in _OPTIONS:
            setattr(self, name, declared[name])

    def _plane_options(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _OPTIONS if name != "num_samples"}
