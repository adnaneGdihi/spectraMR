"""Option vocabularies and defaults of the plane stages that the spec and the stages both read."""

from __future__ import annotations

from typing import Final

#: Percentile of the magnitude below which a voxel counts as background noise.
NOISE_GATE_PERCENTILE = 5.0


#: Value a gated voxel is set to.
NOISE_GATE_MASK_VALUE = 0.0


#: Advertised schedules; mirrors ``MRFConfigSchema.spiral_rotation_schedule``.
ROTATION_SCHEDULES: Final[tuple[str, ...]] = ("golden_angle", "linear", "random")


#: The default keeps every YAML written before ``source`` existed on the physics registry.
DEFAULT_SOURCE: Final[str] = "physics_registry"


#: The registered name of the operator-consistent augmentation, which the chain mounts at its head.
AUGMENTATION_NAME: Final[str] = "operator_consistent_augmentation"
