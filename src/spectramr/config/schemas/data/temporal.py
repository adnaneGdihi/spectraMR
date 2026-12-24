"""Temporal-window block."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TemporalConfigSchema(BaseModel):
    """4D / cine MRI temporal-axis configuration.

    Cine reconstruction tasks operate on 4D volumes shaped
    [H, W, slices, frames]. This block drives indexing, pairing,
    sampling, training, and inference for temporal data:

    - ``glob_pattern`` / ``target_suffix`` / ``target_source``: how the
      index finds cine volumes and how each one gets its target.
    - ``frames_per_window``: number of consecutive frames per training
      patch (8 of 24 typical for cardiac cine).
    - ``frame_axis``: which axis on disk contains the frame index.
      Used by the dataset to permute to TorchIO channel convention.
    - ``temporal_overlap``: frame-overlap between adjacent windows at
      inference (analogous to spatial ``patch_overlap``).

    .. warning::

       ``frames_per_window`` and ``temporal_overlap`` are validated here
       and logged by ``_create_cine_dataset``, but **no tensor is windowed
       by them yet**. No temporal sampler exists (#778) --
       ``CineMRIDataset`` serves whole volumes with every frame in the
       channel slot, so both knobs are declarative only. Two
       consequences follow, so they are stated rather than discovered:
       the epoch is one draw per volume, not per window, and a cohort
       whose volumes disagree on frame count cannot be batched (see
       ``total_frames``).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master switch. When False (default), no temporal "
        "handling is applied (preserves pre-Phase-4c behavior).",
    )
    frames_per_window: int = Field(
        default=8,
        ge=1,
        description="Number of consecutive frames per training patch. "
        "Should evenly divide the total frame count to avoid edge effects.",
    )
    frame_axis: Literal[0, 1, 2, 3] = Field(
        default=3,
        description="Axis of the on-disk 4D tensor that contains the "
        "frame index. ACDC NIfTI 4D = axis 3 (last). FastMRI cine = axis 0.",
    )
    temporal_overlap: int = Field(
        default=2,
        ge=0,
        description="Frame-overlap between adjacent temporal_grid windows "
        "at inference. Higher → smoother reconstruction loops, more compute.",
    )
    total_frames: int | None = Field(
        default=None,
        description="Optional declared total frame count. When set, the "
        "dataset validates each loaded volume against it and raises on the "
        "first disagreement. Leaving it null does NOT make a "
        "heterogeneous-frame-count cohort servable -- frames occupy the "
        "TorchIO channel slot, so volumes of differing frame count cannot be "
        "stacked and collate raises at batch_size>1. Null means 'every volume "
        "already agrees, do not spend a check'; set it to assert that.",
    )
    glob_pattern: str = Field(
        default="**/*4d.nii.gz",
        description="Glob, relative to source.root, matching cine input "
        "volumes. The default is the ACDC NIfTI layout. Widen it to reach the "
        "other formats the loader supports (.nii, .npy, .pt) or a FastMRI-cine "
        "directory -- while it was hardcoded, those were unreachable.",
    )
    target_source: Literal["sibling", "self"] | None = Field(
        default=None,
        description="Where each cine volume's training target comes from. "
        "``sibling``: a paired file on disk named by ``target_suffix`` "
        "(super-resolution / translation). ``self``: the loaded volume is the "
        "target and the input is the same tensor for a degradation transform "
        "to corrupt downstream (the reconstruction setup -- see "
        "``FieldRefDataset``). Required when ``enabled``: silence would have "
        "to be read as one of the two, and reading it as ``self`` on an arm "
        "with no degradation transform trains the identity and reports "
        "excellent PSNR (pitfall #16).",
    )
    target_suffix: str | None = Field(
        default=None,
        description="Filename suffix of the paired target, substituted for "
        "``.nii.gz`` on the input's name (e.g. ``_gt.nii.gz`` beside an input "
        "``*_lr.nii.gz``). Required by, and only meaningful for, "
        "``target_source='sibling'``.",
    )

    @model_validator(mode="after")
    def validate_target_pairing_is_declared(self) -> "TemporalConfigSchema":
        """Refuse to infer the pairing mode from the silence of another field.

        ``target_suffix`` unset could mean "self-paired" or "the author forgot".
        Deriving one from the other is the same defect class as the pre-split
        skip-set that was restated instead of derived (#733): a fact carried in
        a side channel, invisible to the log and to review.
        """
        if not self.enabled:
            return self
        if self.target_source is None:
            raise ValueError(
                "temporal.enabled=true requires an explicit "
                "temporal.target_source. Use 'sibling' (+ target_suffix) when "
                "the target is a paired file on disk, or 'self' when the "
                "loaded volume IS the target and a degradation transform "
                "builds the input. There is no default: guessing 'self' on an "
                "arm with no degradation transform silently trains the "
                "identity."
            )
        if self.target_source == "sibling" and not self.target_suffix:
            raise ValueError(
                "temporal.target_source='sibling' requires "
                "temporal.target_suffix (e.g. '_gt.nii.gz') -- it is the only "
                "thing that names the paired file."
            )
        if self.target_source == "self" and self.target_suffix:
            raise ValueError(
                "temporal.target_suffix is set but target_source='self', so no "
                "sibling is ever read. Drop one: 'sibling' to use the file, or "
                f"the suffix ({self.target_suffix!r}) to self-pair."
            )
        return self

    @model_validator(mode="after")
    def validate_overlap_below_window(self) -> "TemporalConfigSchema":
        if self.enabled and self.temporal_overlap >= self.frames_per_window:
            raise ValueError(
                "temporal.temporal_overlap must be strictly less than "
                "temporal.frames_per_window (otherwise windows don't "
                "advance). Got "
                f"temporal_overlap={self.temporal_overlap}, "
                f"frames_per_window={self.frames_per_window}."
            )
        return self
