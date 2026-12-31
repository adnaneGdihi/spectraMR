"""Transform spec and data processing blocks."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class TransformSpecSchema(BaseModel):
    """One entry of ``data.processing.transforms``.

    Typed so a declaration cannot be silently discarded: with an untyped dict
    an entry the consumer did not look for validated and then vanished.

    ``name`` is REQUIRED, which alone catches the committed arm that spells the
    key ``type:`` instead. Registry membership is checked outside the schema
    (``config/`` may not import ``data/`` -- non-negotiable #5); the builder
    raises on an unregistered name and the Tier-1 audit reports it earlier.

    Kwargs may be nested under ``kwargs:`` (preferred) or written flat beside
    ``name`` -- the flat spelling is what the committed ``graph_encoding`` arms
    use, so ``extra="allow"`` keeps them working. An unknown kwarg is not
    swallowed: it reaches the transform constructor and surfaces as a TypeError.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    name: str = Field(
        ...,
        description=(
            "Registered transform name (see "
            "spectramr.data.chain.registry.list_transforms). Dotted import "
            "paths are NOT supported and never resolved."
        ),
    )
    kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor kwargs for the transform.",
    )

    def resolved_kwargs(self) -> dict[str, Any]:
        """Merge the flat extras with the nested ``kwargs`` block.

        Nested ``kwargs`` wins on a collision, and the merge is the single
        place the two accepted spellings are reconciled.
        """
        extras = dict(self.__pydantic_extra__ or {})
        extras.update(self.kwargs)
        return extras


class DataProcessingConfigSchema(BaseModel):
    """What is done to the VALUES between disk and the model.

    Reads as the pipeline it is: k-space is normalised (and optionally log-scaled)
    first, then the image-domain normalisation and rescale run, then any
    config-driven transforms.

    The four booleans take the ratified ``enable_<thing>`` spelling (165 uses vs
    20 ``use_*``); the nouns they gate keep their names, so
    ``enable_kspace_normalization`` sits directly above ``kspace_percentile`` and
    ``kspace_scale_domain``, which is the group a reader is actually looking for.

    ``resample`` and ``crop_or_pad`` are NOT here: they are already nested
    component blocks, and the phase-9 decomposition groups scalars rather than
    re-parenting blocks that were never flat.
    """

    model_config = _DATA_SUBBLOCK

    # --- k-space scaling ---
    enable_kspace_normalization: bool = Field(
        default=False,
        description="Normalize k-space data by the kspace_percentile magnitude.",
    )
    kspace_percentile: float = Field(
        default=0.99,
        ge=0.0,
        le=1.0,
        description="Percentile (0-1) used for k-space normalization",
    )
    kspace_scale_domain: Literal["kspace", "image", "acs", "acs_window"] = Field(
        default="kspace",
        description=(
            "Where KSpaceNormalizationTransform measures the robust scale. "
            "'kspace' takes the percentile of the k-space magnitude (optionally "
            "over the centre patch, see log_scaling_center_fraction). 'image' is "
            "Parseval-compliant: the percentile of the coil-RSS magnitude AFTER "
            "ifft2c, so the reconstructed IMAGE lands at ~unit scale — the right "
            "choice when losses/metrics are graded in the image domain. "
            "'image' ignores log_scaling_center_fraction (a k-space notion). "
            "'acs' is 'image' over only the centred log_scaling_center_fraction "
            "band of phase-encode lines, so the scale is the same at every rung "
            "and at inference; the audit checks the band lies inside the top "
            "rung's mask. 'acs_window' is 'image' over the centred n x n window, "
            "n = round(log_scaling_center_fraction * W), that every 2-D repetition "
            "mask (Poisson-disc, radial, spiral) contains."
        ),
    )
    kspace_scale_reference: Literal["target", "input"] = Field(
        default="target",
        description=(
            "Which k-space image of the subject KSpaceNormalizationTransform "
            "measures the robust scale on; every k-space image is then divided by "
            "it. 'target' takes the first of kspace/target/input present (the "
            "historical order; on a paired route `kspace` is the target). 'input' "
            "measures it on the input as acquired (under target_mode r2r / "
            "nullspace_r2r, the repetition before the split) and raises if the "
            "subject has no input, which is what prediction must do because "
            "deployment has no target."
        ),
    )
    enable_log_scaling: bool = Field(
        default=False,
        description="Enable robust center-patch dynamic scaling (previously in model)",
    )
    log_scaling_center_fraction: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of center patch used for log_scaling computation; under "
            "kspace_scale_domain 'acs', the fraction of phase-encode lines in the scale band; "
            "under 'acs_window', the window's side as a fraction of W."
        ),
    )

    image_domain_crop_or_pad: tuple[PositiveInt, PositiveInt] | None = Field(
        default=None,
        description=(
            "Resize raw k-space to this [height, width] field of view by centre-"
            "cropping or zero-padding its IMAGE (ifft2c -> crop -> fft2c) at load "
            "time, before coil processing. fastMRI stores a 2x oversampled readout "
            "(640 rows) whose reference reconstructions are the centre 320 x 320. "
            "Served only by the fastMRI/universal k-space loader; any other route "
            "raises. None keeps the stored matrix."
        ),
    )

    # --- image-domain normalisation ---
    # Add a member only together with its dispatch branch in both
    # build_train_transforms and build_val_transforms; otherwise it is inert (pitfall #9).
    normalization_type: Literal[
        "none", "as_stored", "standard", "minmax", "percentile", "robust_percentile"
    ] = (
        Field(
            default="none",
            description="Image normalization strategy: 'standard' (Z-score), 'minmax' (Rescale), 'percentile' (Robust Scale), 'robust_percentile' (Alias for percentile). 'none' on a paired NIfTI arm still applies its legacy percentile rule; 'as_stored' applies nothing (label maps as targets)",
        )
    )
    normalization_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments for normalization strategy (e.g. percentile=0.99)",
    )
    enable_image_normalization: bool = Field(
        default=False,
        description="Normalize image data using ZNormalization (zero mean, unit std)",
    )
    enable_image_rescale: bool = Field(
        default=False,
        description="Rescale image intensities to specific range (default -1 to 1)",
    )
    rescale_range: tuple[float, float] = Field(
        default=(-1.0, 1.0),
        description="Target range for intensity rescaling (min, max)",
    )
    rescale_percentiles: tuple[float, float] = Field(
        default=(0.0, 100.0),
        description="Source percentiles for rescaling (min, max). Use (0.5, 99.5) to reject outliers.",
    )

    @model_validator(mode="after")
    def _rescale_range_is_never_read(self) -> "DataProcessingConfigSchema":
        """Refuse ``rescale_range``: nothing reads it (#2739).

        The image normaliser takes its output range from ``normalization_kwargs.out_range``.
        30 arms declared ``rescale_range: [-1, 1]`` beside ``data_range: 2.0`` and trained on
        (0, 1), so their PSNR read about 6 dB high.
        """
        if "rescale_range" in self.model_fields_set:
            raise ValueError(
                "data.processing.rescale_range is read by nothing: minmax and percentile take "
                "their output range from data.processing.normalization_kwargs.out_range "
                "(#2739). Declare it there, set data_range to its span, and remove "
                "rescale_range."
            )
        return self

    # --- downstream ---
    data_range: float | None = Field(
        default=None,
        description="Explicit data range for metrics (e.g. 2.0 for [-1,1], 1.0 for [0,1]). Overrides dynamic calculation in PSNR/SSIM.",
    )
    transforms: list[TransformSpecSchema] = Field(
        default_factory=list,
        description=(
            "Config-driven transforms, resolved through the transform registry "
            "(spectramr.data.chain.registry). Each entry is {name, kwargs}; "
            "flat kwargs alongside `name` are also accepted. An unregistered "
            "name raises -- it used to be silently discarded."
        ),
    )
