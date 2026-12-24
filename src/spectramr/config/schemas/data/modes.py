"""Per-mode sampler, mode and modes blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.outputs import ModeOutputSchema

SamplerType = Literal[
    "uniform",  # tio.UniformSampler — random spatial patches (train default)
    "full",  # no sampler — whole-volume forward pass (val/infer default)
    "grid",  # tio.GridSampler — sliding-window tiling (Phase 2)
    "label",  # tio.LabelSampler — Phase 5
    "weighted",  # tio.WeightedSampler — Phase 5
    "temporal_uniform",  # 4D random temporal patches (Phase 4c)
    "temporal_grid",  # 4D sliding-window tiling (Phase 4c)
]


class ModeSamplerSchema(BaseModel):
    """Per-mode sampler configuration.

    Phase-3 surface intentionally narrow: enough to override the legacy
    ``samples_per_volume`` / ``queue_length`` fields on a per-mode basis. Phase 2 fills in ``patch_overlap`` /
    ``aggregator`` for grid sampling; Phase 4c fills in temporal options;
    Phase 5 fills in label_* and weight_* for non-uniform samplers.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    type: SamplerType = Field(
        default="uniform",
        description="Sampler kind. 'uniform' = random patches; 'full' = whole "
        "volume; 'grid' = sliding-window (Phase 2); 'label' = class-balanced "
        "from a label map (Phase 5); 'weighted' = probability-map weighted "
        "(Phase 5); 'temporal_*' = 4D (Phase 4c).",
    )
    samples_per_volume: int = Field(
        default=4,
        ge=1,
        description="Random patches per subject per epoch (for type=uniform).",
    )
    queue_length: int = Field(
        default=100,
        ge=1,
        description="TorchIO patch queue RAM buffer length.",
    )
    shuffle: bool = Field(
        default=True,
        description="Shuffle subjects in the queue. Inferred from mode "
        "(true for train, false for val/infer/eval) when modes are derived "
        "from legacy fields.",
    )

    # Phase-2 fields (declared now so Phase 2 doesn't touch the schema again):
    patch_overlap: tuple[int, int, int] | None = Field(
        default=None,
        description="Per-axis overlap for type='grid' (Phase 2). None = auto.",
    )
    aggregator: Literal["average", "hann", "crop"] | None = Field(
        default=None,
        description="GridAggregator strategy for type='grid' (Phase 2). "
        "'hann' recommended for smooth tile borders.",
    )

    # ── Phase 5 — non-uniform sampler variants ──────────────────────────
    label_name: str | None = Field(
        default=None,
        description="(type='label'): name of the label map in the "
        "TorchIO Subject from which to sample. Required for type='label'.",
    )
    label_probabilities: dict[int, float] | None = Field(
        default=None,
        description="(type='label'): per-class sampling probabilities. "
        "Keys are label integer values, values are probabilities (need not "
        "sum to 1 — TorchIO normalizes). Use to oversample minority classes "
        "(lesions, pathology) relative to background.",
    )
    probability_map: str | None = Field(
        default=None,
        description="(type='weighted'): name of the per-voxel probability "
        "map in the TorchIO Subject. Required for type='weighted'. Use to "
        "bias sampling toward, e.g., foreground voxels via a brain mask.",
    )

    @model_validator(mode="after")
    def validate_sampler_required_fields(self) -> "ModeSamplerSchema":
        """Phase 5: validate sampler-specific required fields."""
        if self.type == "label" and self.label_name is None:
            raise ValueError(
                "sampler.type='label' requires sampler.label_name to be set "
                "(name of the label image in the TorchIO Subject)."
            )
        if self.type == "weighted" and self.probability_map is None:
            raise ValueError(
                "sampler.type='weighted' requires sampler.probability_map "
                "to be set (name of the per-voxel probability image in "
                "the TorchIO Subject)."
            )
        return self


class ModeConfigSchema(BaseModel):
    """Per-mode behavior block (one of train/val/infer/eval).

    Phase 3 covers ``sampler``. Phase 2 adds
    ``strict_train_parity`` and ``output``; Phase 1.7 fills in ``role`` for ``mode=eval``.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    sampler: ModeSamplerSchema = Field(
        default_factory=ModeSamplerSchema,
        description="Sampler config for this mode.",
    )

    # ── Phase-2 placeholders (infer-only) ───────────────────────────────────
    strict_train_parity: bool = Field(
        default=False,
        description="(infer mode, Phase 2): refuse to load if the resolved "
        "transform chain diverges from the training-time chain recorded in "
        "the checkpoint metadata.",
    )

    # ── Phase-4d output ordering (infer-only) ───────────────────────────────
    output: "ModeOutputSchema | None" = Field(
        default=None,
        description="(infer mode, Phase 4d): on-disk writer config. "
        "Controls format, per-channel naming/denormalization, and "
        "frame-order preservation for cine outputs. None ⇒ legacy "
        "single-tensor write path.",
    )

    input_sampling: Literal["retrospective", "acquired"] | None = Field(
        default=None,
        description="(infer mode, director route): 'retrospective' = the val chain "
        "undersamples a fully sampled input and a target exists; 'acquired' = the mask is "
        "read from the file and there is no target. Required by run_infer_through_director; "
        "rejected on the train, val and eval blocks.",
    )

    # ── Phase-1.7 placeholders (eval-only) ──────────────────────────────────
    role: Literal["clean_reference", "metric_ref", "uncertainty", "manifest"] | None = Field(
        default=None,
        description="(eval mode): kind of reference artifact this loader "
        "yields. None outside eval mode.",
    )


class DataModesSchema(BaseModel):
    """Top-level mode-dispatch block under ``data.modes``.

    Each field is optional; absent modes are populated by the
    ``derive_modes_from_legacy`` validator on :class:`DataConfigSchema`.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    train: ModeConfigSchema | None = Field(default=None)
    val: ModeConfigSchema | None = Field(default=None)
    infer: ModeConfigSchema | None = Field(default=None)
    eval: ModeConfigSchema | None = Field(default=None)

    @model_validator(mode="after")
    def _val_runs_on_full_volumes(self) -> "DataModesSchema":
        # Validation is built by the plane loader over whole volumes; no
        # code path patch-samples it, so any other sampler would be an unread knob.
        if self.val is not None and self.val.sampler.type != "full":
            raise ValueError(
                f"data.modes.val.sampler.type={self.val.sampler.type!r} is not supported: "
                "validation always runs on full volumes. Remove the data.modes.val block "
                "or set data.modes.val.sampler.type: full (an untyped sampler defaults to "
                "'uniform')."
            )
        return self

    @model_validator(mode="after")
    def _input_sampling_is_infer_only(self) -> "DataModesSchema":
        # Read only by the infer director route; elsewhere it would be an unread knob.
        for name in ("train", "val", "eval"):
            block = getattr(self, name)
            if block is not None and block.input_sampling is not None:
                raise ValueError(
                    f"data.modes.{name}.input_sampling is read only by the infer route. "
                    "Move it to data.modes.infer or remove it."
                )
        return self
