"""The settings the train and val transform chains are built from."""

import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.chain.noise_gate_plan import NoiseGatePlan
from spectramr.data.chain.normalization_plan import (
    CHAIN_FIELD_OF_KNOB,
    NormalizationPlan,
    check_kspace_percentile,
    resolve_normalization,
)
from spectramr.data.plane_spec.coil_plan import CoilPlan, resolve_coil_plan
from spectramr.infrastructure.physics.trajectories import TRAJECTORY_TYPES

logger = logging.getLogger(__name__)


@dataclass
class TransformChainConfig:
    """Configuration for TorchIO transform pipeline.

    Attributes:
        patch_size: Target patch size (H, W) or (H, W, D) for 3D
        standardization_mode: "smart" (crop vs resize), "strict" (always resize), "none"

        augmentation_config: Augmentation configuration (AugmentationConfigSchema)

        trajectory_type: Physics trajectory ("cartesian", "radial", "spiral", "golden_angle", "epi")
        acceleration: k-space undersampling factor
        center_fraction: Center k-space fraction to preserve

        normalize_kspace: Enable k-space normalization
        kspace_percentile: Percentile for k-space normalization
        normalize_images: Enable image normalization (ZNormalization)

        enable_graph_encoding: Enable graph encoding transform
        graph_config: Graph configuration dict (k_neighbors, max_nodes, etc.)
    """

    # Geometry
    patch_size: tuple = (320, 320)
    standardization_mode: str = "smart"  # "smart", "strict", "none"

    # Augmentation
    augmentation_config: AugmentationConfigSchema | None = None

    # Physics
    trajectory_type: str | None = None
    # [SSOT] acceleration/center_fraction default to 1 (no masking at data layer).
    # Actual dynamic masking is handled by training strategies (e.g., DiffusionTrainingStrategy).
    acceleration: int = 1
    center_fraction: float = 1.0
    # `undersampling.mask_direction`: the axis the Cartesian line pattern varies
    # along (None keeps the first spatial axis). `phase`/`readout` resolve
    # through `data.acquisition.phase_encode_axis` (#2160).
    mask_direction: str | None = None
    phase_encode_axis: int | None = None
    # `data.domain.output`: what the loader serves as `input`; image-only transforms refuse k-space.
    output_domain: str = "image"
    # `undersampling.sampling_pattern`: how the loader mask draws its outer samples
    # (None = uniform random lines). Read only when the loader masks (acceleration != 1).
    sampling_pattern: str | None = None

    # Image→k-space bridge (opt-in via data.image_undersampling). When True, a
    # RetrospectiveImageUndersampling transform synthesises an aliased ``input``
    # from a fully-sampled magnitude ``target`` (fft2c → Cartesian mask → ifft2c)
    # so an image-domain corpus (MRIxFields NIfTI) can drive a k-space-
    # acceleration recon arm (exp_c1). Off by default; kspace arms are untouched.
    image_undersampling: bool = False

    # Transversal Digital-Twin degradation (opt-in via physics.digital_twin).
    # When apply is True, a DigitalTwinDegradation transform corrupts the
    # acquisition in the data pipeline (input=corrupted, target=clean), usable
    # by ANY experiment. Off by default; VF strategies corrupt internally.
    digital_twin_config: object | None = None
    digital_twin_apply: bool = False
    # physics.digital_twin.enabled: stamp each subject with its acquired extent, so the
    # twin (in the strategy or this chain) can refuse a crop and unpad a padded slice.
    stamp_acquired_extent: bool = False
    # data.sampling.kspace_truncation: (H, W) of k-space kept, as patch_size, applied before the stamp.
    kspace_truncation: tuple[int, int] | None = None
    digital_twin_degradation_only: bool = True
    # SeedPlan's data_sample root, the seed of every per-sample draw.
    run_seed: int | None = None
    # data.nufft_backend, the NUFFT the non-Cartesian simulation runs on.
    nufft_backend: str = "native"
    # physics.field_strength, the B0 of the scanner profile a twin acquisition block builds.
    digital_twin_field_strength_t: float | None = None

    # Normalization knobs, carried to `resolve_normalization`; the chain reads `normalization`.
    normalize_kspace: bool = False
    kspace_percentile: float = 0.99
    log_scaling: bool = False
    log_scaling_center_fraction: float = 0.25
    # "kspace" (percentile of |k|) or "image" (Parseval: percentile of the
    # coil-RSS magnitude after ifft2c). See DataConfigSchema.kspace_scale_domain.
    kspace_scale_domain: str = "kspace"
    # Subject image the scale is measured on: "target" (historical order) or
    # "input". See ProcessingConfig.kspace_scale_reference.
    kspace_scale_reference: str = "target"

    # Image Normalization Strategy
    # Options: "none", "standard" (Z-score), "minmax" (Rescale), "percentile" (Robust Scale)
    normalization_type: str = "none"
    normalization_kwargs: dict = field(default_factory=dict)

    # Legacy flags (kept for backward compatibility, mapped to normalization_type in post_init)
    normalize_images: bool = False  # Maps to "standard"
    rescale_images: bool = False  # Maps to "minmax"
    rescale_range: tuple = (-1.0, 1.0)
    rescale_percentiles: tuple = (0.0, 100.0)
    # The knobs the config declared rather than defaulted, stamped in the plan's provenance.
    normalization_declared: frozenset = frozenset()
    # data.input_contrast/target_contrast.noise_gate, mapped to subject keys by the reader.
    noise_gate: NoiseGatePlan = field(default_factory=NoiseGatePlan)

    # Advanced
    enable_graph_encoding: bool = False
    # Registry-resolved config-driven transforms as (name, kwargs)
    # pairs, appended to BOTH the train and val chains.
    extra_transforms: list = field(default_factory=list)
    graph_config: dict = field(default_factory=dict)

    # data.pairing.contrasts and target_contrasts together: what a declared step may be served.
    served_contrasts: tuple[str, ...] | None = None
    # physics.data_consistency or a k-space reconstruction: the model reads the batch's k-space.
    reads_measurement: bool = False
    # data.fmri.tr_seconds of a functional run: what a declared slice time must lie below.
    repetition_time_s: float | None = None

    # Dataset type (used to guard transforms against complex data)
    dataset_type: str = "image"

    # Coil handling: the mode derived from physics.coil_processing and the block itself;
    # the chain and the loader read `coil_plan`, never these fields.
    coil_processing_mode: str = "none"
    coil_block: Any = None
    # `rss_image` groups: 2 RSS-combines the stacked M4Raw source and target
    # contrasts separately (`data.pairing.stacked_combine: per_contrast`).
    coil_channel_groups: int = 1
    preserve_complex: bool = False
    num_virtual_coils: int = 4
    # `None` is a MEANING here, not "unset": it selects the full FoV for SVD
    # calibration. The field was absent from this dataclass, so the two reads
    # below -- written defensively as `getattr(..., None)` -- returned None
    # unconditionally and a declared calibration count never reached the
    # transform, while its two siblings above were forwarded correctly.
    svd_calibration_lines: int | None = None
    # data.coils.whitening: ZCA whitening of every coil key at the chain head.
    coil_whitening_enabled: bool = False
    coil_whitening_source: str = "committed"
    # data.coils.dropout / eval_keep: zero physical coils before the whitening.
    coil_dropout_probability: float = 0.0
    coil_dropout_min_coils: int = 2
    coil_eval_keep: tuple[int, ...] | None = None
    coil_eval_keep_reference: str = "full"
    # data.coils.keep_measurement: the validation batch keeps y, mask and stored maps.
    keep_measurement: str = "off"

    # ── Phase 4 (resampling configurability) ──────────────────────────────
    # Carrying the schema as raw dicts (not the Pydantic instances) so the
    # TransformChainConfig stays decoupled from the schema module — the
    # builders consume primitives, not Pydantic models.
    resample_enabled: bool = False
    resample_strategy: str = "reference"  # "reference" | "isotropic"
    resample_target_spacing: tuple[float, float, float] | None = None
    resample_interpolation: str = "bspline"
    resample_anti_aliasing: bool = True

    crop_or_pad_enabled: bool = False
    crop_or_pad_target_shape: tuple[int, int, int] | None = None
    crop_or_pad_padding_mode: str = "reflect"
    crop_or_pad_crop_strategy: str = "center"

    # ── Phase 4b: acquisition metadata ────────────────────────────────────────
    # Reading a Pydantic schema instance (not the underlying dict) here so
    # the transform builder forwards the full config to LoadAcquisitionMetadata.
    acquisition_metadata_config: Any | None = None
    # data.expose.acquisition_params: publish the [TR, TE, TI, alpha, B0] vector per sample.
    publish_acquisition_params: bool = False

    # ── Phase 4f Amendment I: coordinate grid emission ────────────────────────
    coordinate_emission_config: Any | None = None

    # ── Phase 4b-extra: multi-echo bundling + DWI metadata ────────────────────
    multi_echo_enabled: bool = False
    #: ``quantitative.input_holds: complex``: two channels per image.
    complex_images: bool = False
    dwi_metadata_enabled: bool = False
    dwi_metadata_strict: bool = False

    def __post_init__(self):
        """Validate configuration."""
        if not self.patch_size or len(self.patch_size) < 2:
            raise ValueError(f"patch_size must be at least (H, W), got {self.patch_size}")

        if self.standardization_mode not in ("smart", "strict", "none"):
            raise ValueError(
                f"standardization_mode must be 'smart', 'strict', or 'none', "
                f"got {self.standardization_mode}"
            )

        if self.trajectory_type and self.trajectory_type not in TRAJECTORY_TYPES:
            # Raises rather than warns (#1097, CLAUDE.md pitfall #9). `data.trajectory`
            # is typed `str | None` rather than a closed enum, so schema validation
            # cannot catch a typo -- this is the only place it can be caught, and the
            # old `logger.warning` meant `trajectory: spiralll` trained Cartesian while
            # the YAML claimed otherwise.
            raise ValueError(
                f"Unknown trajectory_type: {self.trajectory_type!r}. "
                f"Expected one of {TRAJECTORY_TYPES}."
            )
        check_kspace_percentile(self.kspace_percentile)

    @cached_property
    def coil_plan(self) -> CoilPlan:
        """The arm's coil handling, resolved on first use so a refusal surfaces at chain build."""
        twin = bool(self.digital_twin_apply) and self.digital_twin_config is not None
        return resolve_coil_plan(
            mode=self.coil_processing_mode,
            block=self.coil_block,
            num_virtual_coils=self.num_virtual_coils,
            calibration_lines=self.svd_calibration_lines,
            acceleration=self.acceleration,
            trajectory_type=self.trajectory_type,
            digital_twin_on=twin,
            keep_measurement=self.keep_measurement,
        )

    @cached_property
    def normalization(self) -> NormalizationPlan:
        """The arm's normalization, resolved on first use so a refusal surfaces at chain build."""
        return resolve_normalization(
            {knob: getattr(self, name) for knob, name in CHAIN_FIELD_OF_KNOB.items()},
            dataset_type=self.dataset_type,
            coil_processing_mode=self.coil_plan.mode,
            phase_encode_axis=self.phase_encode_axis,
            declared=self.normalization_declared,
            declared_output=self.output_domain,
        )
