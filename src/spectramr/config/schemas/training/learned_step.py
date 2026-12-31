"""A trained network as one entry of a degradation chain, and what each physics axis changes.

The step declares what it ``provides``. A network trained from 3 T to 64 mT already carries the
noise, blur and contrast of its target, so a physics axis that changes the same thing is refused.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from spectramr.config.schemas.strictness import StrictSchema

__all__ = [
    "AXIS_CHANGES",
    "LEARNED_CONVERTERS",
    "QUALITIES",
    "LearnedStepConfig",
    "refuse_double_counting",
]

Quality = Literal["noise", "resolution", "contrast", "geometry"]
QUALITIES = ("noise", "resolution", "contrast", "geometry")

#: What a degradation axis changes. An axis without an entry is an artefact (motion, ghosts,
#: undersampling, coil faults) that no field-to-field step stands for.
AXIS_CHANGES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        ("complex_gaussian", "rician", "correlated_coil_noise", "gfactor_noise", "adc_quantization"),
        ("noise",),
    ),
    **dict.fromkeys(
        (
            "gibbs", "t2star_blur", "slice_pve", "through_plane_pve", "tse_t2_blur",
            "t1_shot_blur", "offres_blur_noncartesian", "recon_apodization", "zero_fill_interp",
        ),
        ("resolution",),
    ),
    "resolution_snr": ("noise", "resolution"),
    **dict.fromkeys(
        (
            "field_contrast", "stimulated_echo", "magic_angle", "imperfect_fat_sat",
            "imperfect_inversion", "sar_limited_flip",
        ),
        ("contrast",),
    ),
    **dict.fromkeys(
        (
            "b0_geometric_distortion", "geometric_warp", "gradient_nonlinearity",
            "gradient_scaling_drift", "gradwarp_residual",
        ),
        ("geometry",),
    ),
}  # fmt: skip


_FIELD_TO_FIELD = ["noise", "resolution", "contrast"]
#: What a converter name stands for: the networks of exp_qm_06a, 06b and 06c. Every field given
#: beside the name replaces the one here.
LEARNED_CONVERTERS: dict[str, dict[str, Any]] = {
    "gan": {
        "model": "cyclegan_generator",
        "model_kwargs": {"ngf": 32, "num_blocks": 4},
        "provides": _FIELD_TO_FIELD,
    },
    "diffusion": {
        "model": "field_velocity_unet",
        "model_kwargs": {"width": 64},
        "provides": _FIELD_TO_FIELD,
        "runner": "field_bridge",
        "runner_kwargs": {
            "source_t": 3.0,
            "target_t": 0.064,
            "n_steps": 20,
            "sigma_bridge": 0.1,
        },
    },
    # Its k-space is the Fourier transform of the 3 T magnitude image, not acquired data.
    "unrolled": {
        "model": "modl_ulf",
        "model_kwargs": {
            "features": 32,
            "num_layers": 5,
            "num_cascades": 4,
            "data_consistency": "lowpass",
            "blur_cutoff": 0.5,
        },
        "provides": _FIELD_TO_FIELD,
    },
}


class LearnedStepConfig(StrictSchema):
    """One frozen network of the chain, resolved through ``MODEL_REGISTRY``."""

    converter: str | None = Field(
        default=None,
        description=(
            "'gan', 'diffusion' or 'unrolled' fills in the fields below that are not given. An "
            "unknown name raises."
        ),
    )
    model: str = Field(description="Registered model name. An unknown name raises.")
    checkpoint: str = Field(description="Checkpoint file, or a run directory (its best step).")
    part: str = Field(default="generator", description="Checkpoint part to load.")
    sha256: str | None = Field(
        default=None, pattern="^[0-9a-f]{64}$", description="Expected sha256 of the file."
    )
    model_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor arguments; one the model does not declare raises.",
    )
    provides: list[Quality] = Field(
        min_length=1,
        description="What the network already changes. A physics axis changing the same raises.",
    )
    trainable: Literal[False] = Field(
        default=False, description="The chain fit has no gradient, so the step stays frozen."
    )
    training_people: Literal["record", "unknown"] = Field(
        default="record",
        description=(
            "'record' reads the hashed ids written beside the checkpoint and refuses those "
            "people; 'unknown' says there is no record, and every output is stamped with that."
        ),
    )
    runner: str = Field(
        default="forward",
        description="How the network turns an image into the output: 'forward' or 'field_bridge'.",
    )
    runner_kwargs: dict[str, float] = Field(
        default_factory=dict,
        description="field_bridge: source_t, target_t, n_steps, sigma_bridge. forward: none.",
    )
    percentile: float = Field(
        default=99.0,
        gt=0.0,
        le=100.0,
        description="The volume is divided by its value here and cut to [0, 1], as in training.",
    )
    batch_size: int = Field(default=16, ge=1, description="Slices per forward pass.")
    contrast: str | None = Field(
        default=None,
        description="Contrast the weights are for. Must agree with the checkpoint's record.",
    )
    protocol: str | None = Field(
        default=None,
        description="Low-field protocol the weights are for. Must agree with the record.",
    )

    @model_validator(mode="before")
    @classmethod
    def _converter_fills_in(cls, data: Any) -> Any:
        name = data.get("converter") if isinstance(data, dict) else None
        if name is None:
            return data
        if name not in LEARNED_CONVERTERS:
            raise ValueError(
                f"converter {name!r} is not a trained network; known: {sorted(LEARNED_CONVERTERS)}"
            )
        return copy.deepcopy(LEARNED_CONVERTERS[name]) | data

    @field_validator("provides")
    @classmethod
    def _no_repeats(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError(f"provides repeats an entry: {v}")
        return v


def refuse_double_counting(entries: Sequence[str | LearnedStepConfig]) -> None:
    """Raise when a learned step provides what another entry of the chain also changes."""
    steps = [e for e in entries if isinstance(e, LearnedStepConfig)]
    for step in steps:
        for other in entries:
            if other is step:
                continue
            if isinstance(other, LearnedStepConfig):
                name, changes = other.model, tuple(other.provides)
            else:
                name, changes = other, AXIS_CHANGES.get(other, ())
            if both := sorted(set(changes) & set(step.provides)):
                raise ValueError(
                    f"{name!r} changes {both}, which the learned step {step.model!r} already "
                    "provides: drop the axis, or correct `provides`"
                )
