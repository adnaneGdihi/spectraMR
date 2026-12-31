"""Sub-block fields of DataConfigSchema."""

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.auxiliary import (
    CoordinateEmissionConfigSchema,
    LatentDiffusionConfigSchema,
    MetaLearningConfigSchema,
)
from spectramr.config.schemas.data.bart import BartConfigSchema
from spectramr.config.schemas.data.contrast import (
    ContrastConfigSchema,
    ManifestRoleConfigSchema,
    MultiContrastConfigSchema,
)
from spectramr.config.schemas.data.geometry import CropOrPadConfigSchema, ResampleConfigSchema
from spectramr.config.schemas.data.ingestion_native import (
    FmriConfigSchema,
    IsmrmrdConfigSchema,
    OracleBssfpConfigSchema,
)
from spectramr.config.schemas.data.ingestion_paired import (
    BidsPairedConfigSchema,
    FieldRefConfigSchema,
    PngPairedConfigSchema,
)
from spectramr.config.schemas.data.layout_check import LayoutCheckConfigSchema
from spectramr.config.schemas.data.mixed import MixedDataConfigSchema
from spectramr.config.schemas.data.modality_maps import (
    PhaseContrastConfigSchema,
    QuantitativeConfigSchema,
)
from spectramr.config.schemas.data.modality_signal import (
    AcquisitionMetadataConfigSchema,
    PerfusionConfigSchema,
    SpectroscopyConfigSchema,
)
from spectramr.config.schemas.data.modes import DataModesSchema
from spectramr.config.schemas.data.multidomain import MultiDomainConfigSchema
from spectramr.config.schemas.data.precision import PrecisionConfigSchema
from spectramr.config.schemas.data.scan_import import ScanImportConfigSchema
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.solver_items import SolverItemsConfigSchema
from spectramr.config.schemas.data.temporal import TemporalConfigSchema
from spectramr.config.schemas.flow_synthetic import FlowSyntheticConfigSchema


class _DataBlockFields(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    # [CONTRAST-AWARE] Per-contrast normalization configuration
    input_contrast: ContrastConfigSchema | None = Field(
        default=None,
        description="Normalization configuration for input contrast (used in contrast_aware_paired dataset)",
    )
    target_contrast: ContrastConfigSchema | None = Field(
        default=None,
        description="Normalization configuration for target contrast (used in contrast_aware_paired dataset)",
    )

    # [PATTERN C] Per-sample contrast-id conditioning (FiLM)
    multi_contrast: MultiContrastConfigSchema = Field(
        default_factory=lambda: MultiContrastConfigSchema(),
        description=(
            "Opt-in: enable per-sample contrast-id conditioning so a single "
            "model can handle T1/T2/FLAIR/PD by reading a `contrast_idx` "
            "tensor on every batch. Requires every model the batch reaches "
            "-- `model.model_type` and, when declared, "
            "`model.discriminator_component.name` -- to declare "
            "`supports_contrast_conditioning=True`; the Tier-1 audit check "
            "`multi_contrast_model_support` enforces this. Datasets that "
            "expose contrast metadata (M4Raw, slice, contrast_aware_paired) "
            "already inject `contrast_idx` into the batch — this flag is the "
            "user-visible toggle that says 'I expect the model to consume it'."
        ),
    )

    slice_cache_size: int = Field(
        default=2,
        ge=1,
        description=(
            "LRU size (number of post-transform volumes) held by "
            "``SliceVolumeDataset`` when ``slice_2d`` is set. Each cache MISS "
            "re-decodes AND re-transforms a whole [C,H,W,D] volume, so with the "
            "default 2 and a shuffled loader most window accesses miss and pay "
            "the full-volume cost. When the corpus is few volumes with many "
            "slices each (e.g. the stage-1 ULF→HF LDM VAEs) raise this to >= the "
            "volume count to hold every volume resident and eliminate "
            "re-decodes. Trades worker RAM for throughput; no effect on "
            "numerics. Per DataLoader worker."
        ),
    )

    # Manifest role configuration for input/target assignment
    manifest_roles: ManifestRoleConfigSchema = Field(
        default_factory=ManifestRoleConfigSchema,
        description="Configuration for which manifests serve as inputs vs targets (for SSL multi-input)",
    )

    # ── Mode-aware overrides (Phase 3 of TODO/audit/data_layer_unification_plan.md) ──
    # When absent, ``derive_modes_from_legacy`` populates each mode from the
    # legacy top-level fields. New YAMLs can override per-mode behavior
    # (e.g. ``data.modes.train.sampler.type: label``); val is full-volume only.
    modes: DataModesSchema = Field(
        default_factory=DataModesSchema,
        description=(
            "Per-mode sampler / augmentation overrides. When omitted, "
            "behavior matches legacy fields (train: uniform patches + aug; "
            "val: full volumes, no aug; infer/eval: full volumes, no aug). "
            "Builders consume via ``DataConfigSchema.resolve_mode('train')`` etc."
        ),
    )

    # ── Resampling configurability (Phase 4) ────────────────────────────────
    # Both opt-in. When ``enabled=false`` (default), the hardcoded
    # ``_ResampleToReferenceTransform`` and ``_EnsureMinimumSpatialSize``
    # paths are used.
    resample: ResampleConfigSchema = Field(
        default_factory=ResampleConfigSchema,
        description="Spatial resampling for variable-shape MRI data. See "
        "ResampleConfigSchema docstring for the three strategies.",
    )
    crop_or_pad: CropOrPadConfigSchema = Field(
        default_factory=CropOrPadConfigSchema,
        description="Crop-or-pad to a canonical voxel grid. Complements "
        "``resample`` (which changes spacing; crop_or_pad changes count).",
    )

    # ── Quantitative / Bloch (Phase 4b) ─────────────────────────────────────
    # Both opt-in. When ``enabled=false`` (default) both blocks are no-ops and
    # the dataset path is unchanged. See QuantitativeConfigSchema and
    # AcquisitionMetadataConfigSchema docstrings for the emitted batch shape.
    quantitative: QuantitativeConfigSchema = Field(
        default_factory=QuantitativeConfigSchema,
        description="qMRI parameter-map ingestion (T1/T2/PD/...). When "
        "enabled, the dataset emits each map as a separate batch dict key.",
    )
    phase_contrast: PhaseContrastConfigSchema = Field(
        default_factory=PhaseContrastConfigSchema,
        description="Phase-contrast / 4D-flow velocity encoding (venc, scheme, "
        "flux masks). NOT flow matching — see the schema docstring.",
    )
    flow_synthetic: FlowSyntheticConfigSchema = Field(
        default_factory=FlowSyntheticConfigSchema,
        description="Analytic 4D-flow phantom served by dataset_type='flow_synthetic'; "
        "its venc and encoding scheme come from data.phase_contrast.",
    )
    solver_items: SolverItemsConfigSchema = Field(
        default_factory=SolverItemsConfigSchema,
        description="Which references of dataset_type='solver_items' are scored, and up to what.",
    )
    scan_import: ScanImportConfigSchema = Field(
        default_factory=ScanImportConfigSchema,
        description="How DICOM, vendor image and raw scanner files become inputs of the arm.",
    )
    scanner_twin: ScannerTwinConfigSchema = Field(
        default_factory=ScannerTwinConfigSchema,
        description="Simulated patients, protocols and scanners of dataset_type='scanner_twin'.",
    )
    perfusion: PerfusionConfigSchema = Field(
        default_factory=PerfusionConfigSchema,
        description="DCE tracer-kinetic perfusion ingestion (time axis, AIF "
        "source, kinetic model).",
    )
    spectroscopy: SpectroscopyConfigSchema = Field(
        default_factory=SpectroscopyConfigSchema,
        description="MRS / MRSI ingestion (FID length, dwell time, resonance "
        "count, spectral signal model).",
    )
    acquisition_metadata: AcquisitionMetadataConfigSchema = Field(
        default_factory=AcquisitionMetadataConfigSchema,
        description="Per-sample acquisition-scalar ingestion (TE/TR/TI/FA/B0). "
        "When enabled, every sample carries an ``acquisition_metadata`` dict "
        "consumed by AcquisitionEmbedding and BlochConsistencyLoss.",
    )

    # ── Temporal / 4D / cine (Phase 4c) ─────────────────────────────────────
    temporal: TemporalConfigSchema = Field(
        default_factory=TemporalConfigSchema,
        description="4D cine temporal-axis configuration. When enabled, the "
        "dataset folds frames into TorchIO's channel axis and the sampler "
        "dispatches to temporal_uniform / temporal_grid.",
    )

    # ── Multi-domain / dual-loader (Phase 4e) ───────────────────────────────
    multi_domain: MultiDomainConfigSchema = Field(
        default_factory=MultiDomainConfigSchema,
        description="Two-domain training (domain adaptation). When enabled, "
        "DataPipelineDirector.build_multi_domain_dataloaders returns one "
        "loader per declared domain.",
    )

    mixed: MixedDataConfigSchema | None = Field(
        None, description="Real scans in a share of the simulated run's training batches."
    )

    # ── BART / non-Cartesian k-space ingestion (spec E2) ────────────────────
    bart: BartConfigSchema = Field(
        default_factory=BartConfigSchema,
        description="BART .cfl/.hdr non-Cartesian / multi-coil k-space ingestion. "
        "When dataset_type='bart_kspace', bart.bart_dim_map declares each BART "
        "dimension's role and the dataset feeds the existing NUFFT/DCF physics.",
    )

    # ── BIDS low-field/high-field paired ingestion (spec E5) ────────────────
    bids_paired: BidsPairedConfigSchema = Field(
        default_factory=BidsPairedConfigSchema,
        description="BIDS paired-field ingestion (e.g. ulf_paired 64mT↔3T). When "
        "dataset_type='bids_paired', pairs by (subject, contrast) for low→high "
        "domain adaptation.",
    )

    # ── Paired-PNG super-resolution ingestion (brats_sr) ────────────────────
    png_paired: PngPairedConfigSchema = Field(
        default_factory=PngPairedConfigSchema,
        description="Paired-PNG super-resolution (e.g. brats_sr A_LRSI↔A_HRSI). "
        "When dataset_type='png_paired', pairs LR↔HR PNGs by common filename.",
    )

    # ── NIfTI field-reference ingestion (kasper / traveling_heads) ──────────
    field_ref: FieldRefConfigSchema = Field(
        default_factory=FieldRefConfigSchema,
        description="NIfTI field-reference (real B0/B1 map). When "
        "dataset_type='field_ref', pairs anatomy with a real b0_map/b1_map for "
        "the VF real-reference field-scoring seam.",
    )

    # ── Per-arm acquisition-axis declaration ────────────────────────────────
    acquisition_axes: list[str] | None = Field(
        default=None,
        description=(
            "Non-spatial axes THIS arm's acquisition carries, e.g. ['echo']. "
            "The generalisation of data.bart.bart_dim_map's per-arm declaration "
            "to arms that are not BART: a dataset_type-keyed table states a fact "
            "about a whole corpus and cannot express a per-arm one. Declared "
            "axes outrank the per-type annotation. Validated against the Axis "
            "enum, so a typo raises rather than silently exposing nothing. "
            "Leave unset to fall back to the dataset_type annotation; an empty "
            "list is the positive claim that the arm carries NO non-spatial "
            "axis, which rejects a regime requiring one."
        ),
    )

    # ── 4-D BOLD ingestion (the temporal route) ─────────────────────────────
    fmri: FmriConfigSchema = Field(
        default_factory=FmriConfigSchema,
        description="4-D BOLD series. When dataset_type='fmri', reads volumes "
        "with the time axis kept legible (frame order / count / TR on the "
        "Subject) -- the route that makes a TEMPORAL axis claim true.",
    )

    # ── ISMRMRD measured-trajectory k-space (kasper monitored spiral) ───────
    ismrmrd: IsmrmrdConfigSchema = Field(
        default_factory=IsmrmrdConfigSchema,
        description="ISMRMRD measured-trajectory ingestion. When "
        "dataset_type='ismrmrd_kspace', reconstructs from the file's own measured "
        "trajectory via the existing NUFFT/DCF physics.",
    )

    # ── oracle_bssfp phase-cycled stack + real Hz B0 (vf_29 Path A) ──────────
    oracle_bssfp: OracleBssfpConfigSchema = Field(
        default_factory=OracleBssfpConfigSchema,
        description="Phase-cycled bSSFP + analytical Hz B0 ingestion. When "
        "dataset_type='oracle_bssfp', loads the extracted real-interleaved stack "
        "+ Hz B0 for real-data ΔB0 grading (Path A).",
    )

    # ── Latent diffusion / coords / meta-learning (Phase 4f) ────────────────
    latent_diffusion: LatentDiffusionConfigSchema = Field(
        default_factory=LatentDiffusionConfigSchema,
        description="Lazy-encode wrapper for stage-2 latent diffusion. "
        "When enabled, the loader yields encoded latents via a frozen "
        "stage-1 checkpoint.",
    )
    emit_coordinates: CoordinateEmissionConfigSchema = Field(
        default_factory=CoordinateEmissionConfigSchema,
        description="Append a normalized coordinate grid to every batch. "
        "For INR / coord-MLP / position-aware models.",
    )
    precision: PrecisionConfigSchema = Field(
        default_factory=PrecisionConfigSchema,
        description="Floating precision of loaded data (single, double, half or the file's own).",
    )
    meta_learning: MetaLearningConfigSchema = Field(
        default_factory=MetaLearningConfigSchema,
        description="Meta-learning task sampling. Exposes support_size / "
        "query_size / tasks_per_epoch / task_params via YAML instead of "
        "MetaLearningDataset constructor kwargs.",
    )

    layout_check: LayoutCheckConfigSchema = Field(
        default_factory=LayoutCheckConfigSchema,
        description="Batch-layout check (report mode): per-arm waivers for the invariants an "
        "arm legitimately breaks. The check itself always runs; see data/layout_check.py.",
    )
