"""Core and ingestion fields of DataConfigSchema."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.config.schemas.collation import CollationConfigSchema
from spectramr.config.schemas.data.coils import CoilsConfigSchema
from spectramr.config.schemas.data.expose import DataExposeConfigSchema, DataStagingConfigSchema
from spectramr.config.schemas.data.groups import DataGroupsConfigSchema
from spectramr.config.schemas.data.loader import DataLoaderConfigSchema
from spectramr.config.schemas.data.mrixfields import MRIxFieldsDataConfigSchema
from spectramr.config.schemas.data.pairing import DataPairingConfigSchema
from spectramr.config.schemas.data.processing import DataProcessingConfigSchema
from spectramr.config.schemas.data.sampling import DataSamplingConfigSchema
from spectramr.config.schemas.data.source_block import DataSourceConfigSchema
from spectramr.config.schemas.data.sources import (
    CachingPolicy,
    DatasetSourceSchema,
    PriorLoadingConfigSchema,
)
from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema, DataSplitConfigSchema
from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema
from spectramr.config.schemas.m4raw_triplet import M4RawTripletConfigSchema


class _DataCoreFields(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)

    # ---- phase 9: grouped sub-blocks -------------------------------------
    # The flat spellings still LOAD -- `fold_renamed_keys` moves each into its
    # sub-block before validation -- but they are gone from Python. That matters
    # more here than it did for `optimization:`: this block is `extra="ignore"`,
    # so a key the fold table forgot does not raise, it VANISHES and the arm
    # trains on the default (#550). `tests/unit/config/schemas/test_renames.py`
    # pins all 86 pre-phase-9 scalars against that.
    loader: DataLoaderConfigSchema = Field(default_factory=DataLoaderConfigSchema)
    expose: DataExposeConfigSchema = Field(default_factory=DataExposeConfigSchema)
    groups: DataGroupsConfigSchema = Field(default_factory=DataGroupsConfigSchema)
    mrixfields: MRIxFieldsDataConfigSchema = Field(default_factory=MRIxFieldsDataConfigSchema)
    m4raw_triplet: M4RawTripletConfigSchema | None = None
    staging: DataStagingConfigSchema = Field(default_factory=DataStagingConfigSchema)
    coils: CoilsConfigSchema = Field(default_factory=CoilsConfigSchema)
    split: DataSplitConfigSchema = Field(default_factory=DataSplitConfigSchema)
    domain: DataDomainConfigSchema = Field(default_factory=DataDomainConfigSchema)
    processing: DataProcessingConfigSchema = Field(default_factory=DataProcessingConfigSchema)
    sampling: DataSamplingConfigSchema = Field(default_factory=DataSamplingConfigSchema)
    pairing: DataPairingConfigSchema = Field(default_factory=DataPairingConfigSchema)
    source: DataSourceConfigSchema = Field(default_factory=DataSourceConfigSchema)
    # No default instance: an absent block means "not declared", and a phase or
    # readout line mask then raises at build instead of guessing an axis (#2160).
    acquisition: DataAcquisitionSchema | None = Field(
        default=None,
        description=(
            "The dataset's phase-encode axis and acquired phase-encode lines; "
            "required by undersampling.mask_direction: phase/readout. See "
            "config/schemas/data_acquisition.py."
        ),
    )

    # --- 1. The Source ---
    dataset_type: str = Field(
        default="kspace",
        description="Canonical dataset type: e.g., 'kspace', 'image', 'nifti', 'nifti_paired', 'preprocessed', 'npy_slice', 'dicom'",
    )

    known_dataset: str | None = Field(
        default=None,
        description=(
            "DEPRECATED: Use dataset_type='m4raw' instead. Only the value 'm4raw_multicoil' is "
            "read; every other value is inert. Retired from inprogress/ and templates/; it "
            "remains only in the baselined non-inprogress arms tracked by "
            "tests/unit/config/schemas/test_data.py::test_dead_data_keys_only_fall."
        ),
    )

    use_repetitions: bool | None = Field(
        default=None,
        description=(
            "NEX repetition averaging: group repetition files by stem and serve "
            "target=mean(reps). None (default) means the ROUTE's own default -- "
            "dataset_type 'm4raw' averages repetitions (True). No other route "
            "reads this knob, so declaring true on one advertises a NEX reference "
            "that is never built (witness `nex_reference_route`, error)."
        ),
    )

    slice_level_records: bool = Field(
        default=False,
        description=(
            "M4Raw only (#1757): index one record per (group, slice) and read "
            "f['kspace'][slice] for every repetition, instead of one record per "
            "(patient, contrast) group that loads every repetition in full to "
            "serve samples_per_volume patches of one slice. Each record is a "
            "depth-1 subject: sampling.patch_size must have depth 1 and the train "
            "sampler must draw samples_per_volume: 1 (or be type 'full'), which "
            "the audit check slice_level_records_queue_shape enforces; an epoch "
            "then visits every slice once. Under coils.processing_mode 'rss' the "
            "phase-reference coil is chosen per slice on both routes, so a slice "
            "record equals that slice of its group. Off by default: no arm changes behaviour."
        ),
    )

    extra_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments for dataset factory",
    )

    # --- 1a. The Datasets (Multi-Source) ---
    datasets: list[DatasetSourceSchema] = Field(
        default_factory=list,
        description="List of dataset sources for multi-dataset loading or explicit path override",
    )

    # 2.5D slab collation mode
    multislice_enabled: bool = Field(
        default=False,
        description=(
            "Treat a [B, C, H, W] batch with C > 2 and C even as stacked "
            "multi-slice complex k-space, rather than inferring it from the "
            "shape. Read by the reconstruction strategy and its mixin. "
            "Previously undeclared: both read it through "
            "`hasattr(config.data, 'multislice_enabled')`, which this block's "
            "extra='ignore' made permanently False, so the multi-slice branch "
            "could never execute and the flag the docstrings advertise could "
            "never fire (pitfall #16). Default False keeps every existing arm "
            "byte-identical."
        ),
    )

    # --- Collation Strategy Configuration ---
    collation: CollationConfigSchema = Field(
        default_factory=CollationConfigSchema,
        description=(
            "Collation strategy configuration for batch assembly. "
            "Controls how individual samples are collated into batches during data loading. "
            "See CollationConfigSchema for available strategies and parameters."
        ),
    )

    # --- 3. The Physics (Degradation & Simulation) ---
    # Acceleration and center_fraction are owned by the top-level `undersampling` block.

    # [PHYSICS] Trajectory for Non-Cartesian Acquisition
    trajectory: str | None = Field(
        default=None,
        description="Non-Cartesian trajectory type (e.g. spiral, radial) for simulated acquisition",
    )
    nufft_backend: Literal["native", "cuda"] = Field(
        default="native",
        description=(
            "NUFFT for non-Cartesian data: 'native' (Rust; the data's device picks the CPU kernel or "
            "the CUDA kernel, which needs the cuda wheel) or 'cuda' (CUDA tensors only). A backend "
            "that cannot serve the run's device raises; the data is never moved."
        ),
    )

    # --- 4. The Logistics ---
    test_split: float = Field(default=0.1, ge=0, le=1)
    #: Opt-in switch for the held-out test split. ``test_split`` alone does NOT
    #: carve one out.
    #:
    #: This is deliberate and load-bearing. ``test_split`` was declared and read
    #: by nothing (#665), and it defaults to 0.1, so **800 committed arms carry a
    #: non-zero value they never asked to act on** (657 at 0.1, 143 at 0.15;
    #: exactly 2 set it to 0). Honouring the declared value would retroactively
    #: remove 10-15% of the training data from every one of them and change every
    #: published number -- a silent, repo-wide behaviour change dressed up as
    #: "wiring an existing knob".
    #:
    #: So the fraction stays as declared and the ACTION becomes explicit: an arm
    #: gets a test split when it says so. Flipping this default is a one-line
    #: change if the corpus is ever migrated deliberately.
    enable_test_split: bool = Field(
        default=False,
        description=(
            "Hold out a test split: a `test_split` fraction of a paired manifest the config "
            "partitions or, under split.type 'random', of data.source.index_path; or, under "
            "split.type 'manifest', the split_hint test side of data.source.index_path. "
            "Default False: 800 arms carry a non-zero `test_split` "
            "by default rather than by intent (issue #665)."
        ),
    )

    # --- Smoke / debug subsampling ---
    # Cap the number of records materialized per split. The TorchIO
    # ``SubjectsDataset`` builder is eager (every record is loaded +
    # coil-processed up front), so the build cost scales linearly with
    # split size. For a 10-iteration smoke test that build dominates the
    # wallclock; capping the split to a handful of subjects collapses the
    # build from minutes to seconds without weakening config/wiring
    # validation. ``None`` (default) means no cap — production training
    # uses the full split.

    # --- audit_plan_novel.md Idea 2 ---
    # Score-field tomography needs the acquisition-parameter vector
    # (TR, TE, TI, alpha, B0) on every batch. Datasets that can read this
    # from DICOM / JSON metadata expose it under
    # ``batch["acquisition_params"]`` when this flag is true.
    # Disabled by default for backward compatibility; the Tier-1 audit
    # check ``acquisition_params_required_for_score_field`` enforces
    # it when ``training_mode == "score_field_tomography"``.
    image_undersampling: bool = Field(
        default=False,
        description=(
            "Image→k-space bridge: synthesise an aliased 'input' from a fully-"
            "sampled magnitude image (fft2c → Cartesian mask → ifft2c, physics "
            "SSOT) so an image-domain corpus (e.g. MRIxFields NIfTI) can drive a "
            "k-space-acceleration recon arm (exp_c1 federated VF). The mask uses "
            "the top-level acceleration/center_fraction. Off by default; k-space "
            "datasets that already carry undersampled k-space must NOT enable it."
        ),
    )
    phase_encode_axis: Literal[-2, -1] | None = Field(
        default=None,
        description=(
            "Phase-encode direction for EPI distortion correction "
            "(fMRI §2). The audit "
            "``epi_phase_encode_direction_required`` enforces it when "
            "training_mode='beltrami_epi_distortion'."
        ),
    )

    # PDE-benchmark dataset selector (active only when
    # dataset_type='pde_synthetic'). Picks the operator-learning
    # problem generated on-the-fly by spectramr.data.plane.datasets.burgers / darcy.
    pde_problem: str | None = Field(
        default=None,
        description=(
            "PDE benchmark when dataset_type='pde_synthetic'. "
            "Allowed values: 'burgers_1d', 'darcy_2d'. "
            "Defaults to 'burgers_1d' when unset."
        ),
    )

    # --- 5. Components ---
    augmentation: AugmentationConfigSchema = Field(default_factory=AugmentationConfigSchema)
    caching: CachingPolicy = Field(default_factory=CachingPolicy)
    prior_loading: PriorLoadingConfigSchema = Field(default_factory=PriorLoadingConfigSchema)

    # --- 6. Advanced / Optional ---
    return_image_domain: bool = Field(
        default=False,
        description="Return image domain target for perceptual losses (SSIM/LPIPS)",
    )
