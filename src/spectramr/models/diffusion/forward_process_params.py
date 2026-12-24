"""The params of each registered forward process: what a ``process: {type, params}`` node may declare.

Every field is optional, and only the declared ones reach the process, so a process keeps
its own constructor defaults. The undersampling block and the run's own facts (horizon,
device, matrix size, log scaling) are forced by the generator, never declared here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

__all__ = [
    "PROCESS_FORCED",
    "CartesianMaskParams",
    "GoldenAngleSpiralParams",
    "GoldenAngleSpokesParams",
]

#: What the generator supplies to the process it builds: the run's facts and every key
#: ``resolve_undersampling_kwargs`` returns (the ``undersampling`` block is their one owner).
PROCESS_FORCED: frozenset[str] = frozenset(
    {
        "num_timesteps",
        "device",
        "kspace_log_scaled",
        "im_size",
        "max_acceleration",
        "base_acceleration",
        "center_fraction",
        "min_center_fraction",
        "mask_type",
        "seed",
        "schedule_type",
        "schedule_kwargs",
        "enable_dynamic_mask",
        "train_identity_rung",
        "enforce_nested",
        "nested_tolerance",
        "mask_direction",
        "phase_encode_axis",
    }
)


class _ProcessParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CartesianMaskParams(_ProcessParams):
    """Forward noise added on top of the mask ladder."""

    forward_noise_sigma: float | None = None
    forward_noise_schedule: str | None = None


class _OffGridParams(_ProcessParams):
    trajectory_extent: float | None = None
    least_squares_iterations: int | None = None


class GoldenAngleSpokesParams(_OffGridParams):
    num_spokes: int | None = None
    samples_per_spoke: int | None = None
    density_compensation: str | None = None


class GoldenAngleSpiralParams(_OffGridParams):
    num_interleaves: int | None = None
    num_turns: float | None = None
    samples_per_interleave: int | None = None
