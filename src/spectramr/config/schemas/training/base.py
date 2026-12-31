"""The live ``training:`` block schema (``TrainingStrategyConfigSchema``) and its diffusion/latent sub-schemas."""

import logging
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from spectramr.config.schemas.training.multi_param_universal import UniversalMappingSchema
from spectramr.core.seeding import Determinism

from ..enums import DIFFUSION_PARADIGM_ALIASES, NoiseSchedule
from ..renames import reject_renamed_keys
from ..strictness import StrategySchema, StrictSchema
from .ambient import AmbientTrainingConfigSchema
from .bloch_field import BlochFieldConfig, BlochSynthConfig
from .brenier import BrenierSynthesisConfig
from .calibrated_qmap import CalibratedQMapConfigSchema
from .cartoon_texture_safe import CartoonTextureSafeConfig
from .certified_robustness import CertifiedRobustnessConfig
from .confluence import ConfluenceConfig
from .cross_field import CrossFieldConfig, FieldCocycleConfig, FieldFlowConfig
from .cross_modal import CrossModalConfig
from .cycle_bloch import CycleBlochConfig
from .degradation_policy import DegradationPolicyConfig
from .disentangled import DisentangledConfigSchema
from .disentangled_diffusion import DisentangledDiffusionConfigSchema
from .disentangled_vae import DisentangledVAEConfig
from .distillation import DistillationTrainingConfigSchema
from .doob_bridge import DoobBridgeConfig
from .equivariant_imaging import TrainingConfigEquivariantImaging
from .field_bridge import FieldBridgeConfig
from .field_cold_diffusion import FieldColdDiffusionConfig
from .field_conditioned_inr import FieldConditionedINRConfig
from .field_fno import FieldFNOConfig
from .field_guided_diffusion import FieldGuidedDiffusionConfig
from .field_wiener import FieldWienerConfig
from .fine_tune import FineTuneSchema
from .fisher_rao_geodesic import FisherRaoGeodesicConfig
from .generative_refiner import GenerativeRefinerConfig
from .geomamba_ulf import GeoMambaULFTrainingConfigSchema
from .guided_sr import GuidedSRConfigSchema
from .hamiltonian_acquisition import HamiltonianAcquisitionConfig
from .heteroscedastic_ulf import HeteroscedasticULFConfig
from .koopman_field import KoopmanFieldConfig
from .kspace_inr import KSpaceINRTrainingConfigSchema
from .levy_denoising import LevyDenoisingTrainingConfigSchema
from .lora_modulation import LoRAModulationConfig
from .low_rank_sparse import LowRankSparseTrainingConfigSchema
from .mccann_field_path import McCannFieldPathConfig
from .monotone_field import MonotoneFieldConfig
from .multi_echo_b0_fit import MultiEchoB0FitConfig
from .phase_contrast import (
    MRSQuantificationConfig,
    PerfusionKineticConfig,
    PhaseContrastFlowConfig,
)
from .pipeline import MultiTrainingConfigSchema, StageEnvironmentSchema
from .quality_matching import QualityMatchingConfig
from .recoverability_vib import RecoverabilityVIBConfig
from .scan_agent import ScanAgentSchema
from .scan_policy import ScanPolicySchema
from .scan_world import ScanWorldTrainingConfigSchema
from .scattering_besov import ScatteringBesovConfig
from .scoring_ladder import ScoringLadderConfigSchema
from .segmentation import SegmentationConfig
from .sparse_frame import SparseFrameConfig
from .ssdu import SSDUTrainingConfigSchema
from .ssl_views import ContrastiveTrainingConfigSchema, DinoTrainingConfigSchema
from .steerable_synthesis import SteerableSynthesisConfig
from .strategy_knobs_2026_06 import (
    CorticalConformalFMRIReconTrainingConfigSchema,
    HRFManifoldDiffusionTrainingConfigSchema,
    InverseBlochPhaseTrainingConfigSchema,
    MAEPretrainingTrainingConfigSchema,
    MRISLAMTrainingConfigSchema,
    QSMPipelineTrainingConfigSchema,
    QSpaceDiffusionTrainingConfigSchema,
    RiemannianDFCDiffusionTrainingConfigSchema,
    RiemannianMRFDiffusionTrainingConfigSchema,
    SchrodingerBridgeTrainingConfigSchema,
    ScoreFieldTomographyTrainingConfigSchema,
    SliceToVolumeTrainingConfigSchema,
    SpatiotemporalMRFReconTrainingConfigSchema,
    SpinSDETrainingConfigSchema,
    SyntheticPathologyAugTrainingConfigSchema,
    TrainingConfigTrajectoryRecon,
    TTTTrainingConfigSchema,
    VFConsistencyDistillationTrainingConfigSchema,
)
from .strategy_knobs_2026_08 import (
    AdaptiveSFCHSSCTrainingConfigSchema,
    BeltramiEPIDistortionTrainingConfigSchema,
    BlochEquivariantTranslationTrainingConfigSchema,
    ConformalDiffusionReconTrainingConfigSchema,
    ConformalMRFDictlessReconTrainingConfigSchema,
    CRLBMRFPulseDesignTrainingConfigSchema,
    CrossScannerMRFHarmonisationTrainingConfigSchema,
    DTN2STrainingConfigSchema,
    IBActiveAcquisitionTrainingConfigSchema,
    PrivilegedLearningTrainingConfigSchema,
    RiemannianBlochDiffusionTrainingConfigSchema,
    SpatiotemporalAdaptiveSFCReconTrainingConfigSchema,
)
from .tall_sr import TALLSRTrainingConfigSchema
from .teichmuller import TeichmullerTrainingConfigSchema
from .ulf_dps import UlfDpsConfig
from .ulf_lowpass import UlfLowpassConfig
from .ulf_map import UlfMapConfig
from .ulf_redegrad_tta import UlfReDegradationTTAConfig

logger = logging.getLogger(__name__)

#: What an undeclared ``training.diffusion.degradation`` means: the k-space mask ladder.
DEFAULT_COLD_DEGRADATION = "kspace_mask"


def resolve_cold_degradation(declared: str | None) -> str:
    """The cold-diffusion forward process an arm trains and predicts with.

    One owner for the schema default: the field is ``None`` when undeclared, and a
    dumped config carries that ``None``, so ``dict.get(key, default)`` never sees the
    default. Each consumer still refuses a process it does not implement.
    """
    return DEFAULT_COLD_DEGRADATION if declared is None else declared


class DiffusionTrainingConfigSchema(StrategySchema):
    """Diffusion-specific training parameters (sub-section of training).

    Located at: training.diffusion
    Used when training_mode = 'diffusion' or similar.

    StrategySchema (extra='allow', frozen) — forwards diffusion-specific knobs
    read downstream via getattr; now immutable (was silently mutable).
    """

    # Core diffusion parameters.
    #
    # The bound and the enum below were harvested from the deleted
    # `TrainingConfigDiffusion`, which was strict where this class was loose.
    #
    # Both were verified free before landing: across all 725 constructible arms,
    # `noise_schedule` takes only `cosine` (167) and `linear` (33) -- both enum
    # members -- and no arm declares `timesteps < 1`.
    timesteps: int | None = Field(
        default=1000,
        ge=1,
        description="Number of diffusion timesteps",
    )
    #: A CLOSED vocabulary, not a free string. As `str | None` this accepted any
    #: value, so `noise_schedule: cosnie` parsed happily and the scheduler fell
    #: through to whatever its own default was -- a silent fallback on a knob
    #: that decides the forward process (non-negotiable #3). `NoiseSchedule` is
    #: a `str` Enum, so downstream `== "cosine"` comparisons are unaffected.
    noise_schedule: NoiseSchedule | None = Field(
        default=NoiseSchedule.COSINE,
        description="Noise schedule: linear, cosine, sqrt, quadratic",
    )
    # #799: `DiffusionTrainingStrategy.__init__` forwards these two to the noise
    # scheduler unconditionally, but this -- the class `training.diffusion`
    # actually mounts -- did not declare them. `extra='allow'` meant an arm that
    # spelled them in YAML worked and the other 30-odd raised AttributeError at
    # construction. Values and bounds mirror `TrainingConfigDiffusion`, the
    # schema that always carried them, so a declaring arm is unaffected.
    beta_start: float = Field(
        default=0.0001, ge=0, le=1, description="Starting value for noise schedule"
    )
    beta_end: float = Field(default=0.02, ge=0, le=1, description="Ending value for noise schedule")

    # Sampling
    sampler: str | None = Field(
        default="ddpm",
        description="Sampler: ddpm, ddim, predictor_corrector, dpm_solver",
    )
    sampling_steps: int | None = Field(
        default=100, description="Number of sampling steps for inference"
    )

    # Conditioning
    cond_drop_prob: float | None = Field(
        default=0.1,
        description=(
            "Per-sample probability of zeroing the condition in training. Read only when "
            "declared and with `condition_on_input`; k-space and image cold diffusion have no "
            "concatenated condition and ignore it"
        ),
    )
    guidance_scale: float | None = Field(
        default=7.5,
        description=(
            "Classifier-free guidance scale of the pixel reverse chain. Read only when "
            "declared; with `condition_on_input` a value other than 1 needs `cond_drop_prob` > 0"
        ),
    )
    condition_on_input: bool = Field(
        default=False,
        description=(
            "Concatenate the (low-res / ULF) input batch onto the noised target "
            "along the channel axis before the denoiser, turning standard "
            "image-domain diffusion into measurement-conditioned reconstruction. "
            "The model's in_channels must account for the extra channels (noisy "
            "target + condition). Default False keeps the historical "
            "unconditional behaviour; skipped for cold/latent diffusion and when "
            "smaps were already concatenated."
        ),
    )
    denoise_from_timestep: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Start the validation chain of an unconditional pixel-space arm at this step from "
            "the noised input image, so the sample is a denoised input. None starts from pure "
            "noise, whose sample is unrelated to the paired target"
        ),
    )

    # Model specifics
    type: str | None = Field(
        default=None,
        description="Diffusion type: ColdDiffusion, GaussianDiffusion, LatentDiffusion",
    )
    prediction_type: str | None = Field(
        default="epsilon", description="Prediction type: epsilon, sample, v_prediction"
    )

    # Degradation
    degradation: str | None = Field(
        default=None,
        description=(
            "Degradation type: physics, gaussian, kspace_mask, blur, rician. "
            "GraphColdDiffusionStrategy reads it (None = kspace_mask; it accepts "
            "kspace_mask and rician and raises on anything else)."
        ),
    )
    rician_sigma_max: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Rician cold-diffusion forward process: noise std at t = T-1, as a "
            "fraction of each image's p99 magnitude; sigma_t = rician_sigma_max * "
            "t / (T-1). Required by, and only accepted with, degradation: rician."
        ),
    )
    validation_timestep: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Degradation level GraphColdDiffusionStrategy tells the model the "
            "validation input sits at (None = 0, the clean end, where a cold model "
            "learns the identity). Must be < timesteps."
        ),
    )
    degradation_source: str = Field(
        default="input",
        description=(
            "Which tensor the cold-diffusion forward process degrades: 'input' "
            "(the measurement, e.g. M4Raw rep[0]) or 'target' (the clean "
            "NEX-averaged supervision signal). Must match what VALIDATION "
            "degrades, which is always the input -- re-masking the target at "
            "validation leaks ground truth. Training used to degrade the TARGET "
            "unconditionally (issue #536), so the model learned to inpaint "
            "noise-free k-space and was then graded on inpainting AND denoising "
            "single-rep k-space, a distribution it never saw. Default 'input' is "
            "the validation-consistent choice; 'target' reproduces pre-fix runs."
        ),
    )

    # Numerical stability
    enforce_output_range: bool | None = Field(
        default=False,
        description="Clamp the generator output to [-1, 1] in the image-domain strategies.",
    )

    # Loss weighting
    lambda_mse: float | None = Field(default=1.0, description="MSE loss weight")

    cross_modal: CrossModalConfig | None = Field(
        default=None,
        description="Source-modality conditioning read by XDiffusionTrainingStrategy only.",
    )

    @field_validator("degradation_source")
    @classmethod
    def _validate_degradation_source(cls, value: str) -> str:
        """Reject an unadvertised source at load time (pitfall #9, no fallback)."""
        allowed = {"input", "target"}
        if value not in allowed:
            raise ValueError(
                f"training.diffusion.degradation_source must be one of "
                f"{sorted(allowed)}, got {value!r}."
            )
        return value

    @model_validator(mode="after")
    def _rician_sigma_needs_rician(self) -> "DiffusionTrainingConfigSchema":
        """A Rician noise ceiling is read only by the Rician forward process."""
        rician = self.degradation == "rician"
        if rician and self.rician_sigma_max is None:
            raise ValueError("training.diffusion.degradation: rician needs rician_sigma_max.")
        if not rician and self.rician_sigma_max is not None:
            raise ValueError(
                f"training.diffusion.rician_sigma_max is read only with degradation: "
                f"rician, not {self.degradation!r}."
            )
        level, horizon = self.validation_timestep, self.timesteps
        if level is not None and horizon is not None and level >= horizon:
            raise ValueError(
                f"training.diffusion.validation_timestep={level} must be < timesteps={horizon}."
            )
        return self

    # The first NESTED rename mount in the codebase (`training.diffusion`, not
    # `training`). Mounting it is not optional bookkeeping: `renames_for_block`
    # serves a record to the validator whose mount path matches, so a record
    # declared with `mount="training.diffusion"` and no validator here is
    # registered, reachable, and silently never fires -- the exact three-claim
    # gap the reachability contract is about.
    # pydantic accepts the classmethod at runtime; its protocol types cannot describe one.
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.diffusion"))  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# The paradigm selector: a discriminated union over `training.diffusion.type`
# --------------------------------------------------------------------------- #
#
# `training.diffusion` is meant to be the interface between the user and the
# creation patterns -- it should say WHICH generative paradigm trains this arm
# and select a construction path. As one `extra="allow"` class it did neither: a
# typo became a live untyped attribute that downstream `getattr` read, and `type`
# was a free string nothing branched on.
#
# The union IS the factory. An unknown tag raises at parse with every valid tag
# named, which satisfies non-negotiable #3 and `restruct.md`'s "factory over
# if/elif chains" without a single `if`.
#
# WHY THESE LIVE HERE rather than in the `config/schemas/training/diffusion_paradigm.py`
# the plan suggested: every variant must inherit `DiffusionTrainingConfigSchema`
# (for its 17 shared fields AND its rename validators), and `base.py` already
# imports its siblings -- so a separate module importing the base back would be a
# cycle. Defining them beside the base is the cycle-free option and keeps code
# that changes together in one place.
#
# MEMBERSHIP FOLLOWS WHAT THE FRAMEWORK IMPLEMENTS, NOT WHAT THE CORPUS USES.
# `ddim` and `chi_square` have zero arms and are members anyway: the `ddim`
# sampler is registered and chi-square has three implementations, so the reverse
# processes exist and only the config vocabulary was missing. Withholding a tag
# makes `type: ddim` raise for a user exploring it, which is the opposite of what
# a research framework is for. This is NOT in tension with phase 1.3, which
# deleted names that duplicated a canonical key or bound to the wrong class:
# those made the framework ambiguous, an unused paradigm makes it larger.
#
# STRICTNESS IS PER VARIANT, AND IT IS MEASURED, NOT ASSUMED. Corpus census of
# keys each paradigm's arms declare that the schema does not (2026-08-12, after
# the `num_timesteps` fold removed the largest one):
#
#   score_based (11 arms)      0 undeclared keys  -> extra="forbid", free
#   ddpm (4)                   0                  -> extra="forbid", free
#   rectified_flow (1)         0                  -> extra="forbid", free
#   ddim (0), chi_square (0)   0 by construction  -> extra="forbid"
#   cold (108)                11 undeclared keys  -> extra="allow", see below
#   latent_diffusion (1)       3                  -> extra="allow"
#   untagged (75)              4                  -> extra="allow"
#
# A zero-arm variant starts strict deliberately: there is no legacy YAML to
# accommodate, so the first arm to use it gets typed validation from day one
# rather than inheriting a permissive block it never needed.
#
# `cold` and `latent` stay permissive TRANSITIONALLY because three of their keys
# -- `clip_sample`, `clip_sample_range`, `dynamic_thresholding_func` -- have no
# reader anywhere in `src/`. None of the three available homes is honest for
# them: a typed field advertises an unread knob (#8), a `raise` rename record
# makes live `inprogress/` arms unloadable, and silently dropping them is the
# defect this whole cleanup exists to remove. They need an owner decision, and
# until then the variant says so rather than pretending.


class UnspecifiedParams(DiffusionTrainingConfigSchema):
    """Transitional variant for the 75 arms that declare no ``type``.

    Reproduces today's behaviour exactly, so landing the union is
    behaviour-neutral. An arm gains strictness the moment it declares a tag.

    The discriminator CANNOT simply be made required: many of these are
    non-diffusion arms carrying a vestigial block, and requiring the tag would
    make them unloadable. Drain this variant via the corpus gate, then delete it
    and make ``type`` required -- the same ratchet shape as ``fold`` -> ``raise``.
    """

    type: Literal[None] = None


class ColdParams(DiffusionTrainingConfigSchema):
    """Cold diffusion: deterministic degradation instead of Gaussian noise."""

    type: Literal["cold"] = "cold"


class DDPMParams(DiffusionTrainingConfigSchema):
    """Ancestral DDPM sampling."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
    type: Literal["ddpm"] = "ddpm"


class ScoreBasedParams(DiffusionTrainingConfigSchema):
    """Score-based / SDE diffusion."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
    type: Literal["score_based"] = "score_based"


class DDIMParams(DiffusionTrainingConfigSchema):
    """Deterministic implicit sampling.

    Zero arms declare this today. That is not a reason to withhold it: the
    ``ddim`` sampler IS registered, so the reverse process exists and only the
    config vocabulary was missing -- without this variant `type: ddim` raises,
    which closes the framework against exactly the exploration it is for.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
    type: Literal["ddim"] = "ddim"


class RectifiedFlowParams(DiffusionTrainingConfigSchema):
    """Rectified flow -- straight-line transport rather than a noising chain."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
    type: Literal["rectified_flow"] = "rectified_flow"


class ChiSquareParams(DiffusionTrainingConfigSchema):
    """Chi-square degradation, for magnitude/multi-coil noise statistics.

    Zero arms today, three implementations behind it: ``ChiSquareColdDiffusion``,
    and the ``chi_square_diffusion`` / ``simple_chi_square_diffusion`` models.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
    type: Literal["chi_square"] = "chi_square"


class LatentDiffusionParams(DiffusionTrainingConfigSchema):
    """Diffusion in a learned latent space."""

    type: Literal["latent_diffusion"] = "latent_diffusion"


#: The paradigm selector. Discrimination requires the tag to be PRESENT, so
#: `TrainingStrategyConfigSchema._tag_diffusion_paradigm` injects the untagged default
#: before validation -- without it, the 75 untagged arms raise "Unable to extract
#: tag using discriminator 'type'".
DiffusionParadigmParams = Annotated[
    UnspecifiedParams
    | ColdParams
    | DDPMParams
    | DDIMParams
    | ScoreBasedParams
    | RectifiedFlowParams
    | LatentDiffusionParams
    | ChiSquareParams,
    Field(discriminator="type"),
]


class LatentTrainingConfigSchema(StrategySchema):
    """Latent/VAE-specific training parameters (sub-section of training).

    Located at: training.latent
    Used when training_mode = 'vae', 'vqvae', etc.

    NOTE: latent_dim is SSOT in training schema (objectives is deprecated).

    StrategySchema (extra='allow', frozen) — forwards latent-specific knobs
    read downstream via getattr; now immutable (was silently mutable).

    KL-annealing knobs accept two spellings (audit 2026-07-18). Experiment
    YAMLs were authored with ``enable_kl_annealing`` / ``kl_anneal_start`` /
    ``kl_anneal_end`` while the resolver in
    ``models/losses/computers/unified_vae.py`` reads ``anneal_kl_beta`` /
    ``kl_beta_start`` / ``kl_beta_end``. The two never met, so every arm that
    asked for a KL warm-up got beta pinned at ``kl_beta_end`` from step 0 —
    the classic posterior-collapse setup that warm-up exists to prevent.
    ``AliasChoices`` folds both spellings onto one canonical field so the
    weight has a single resolver (pitfall #13b applied to the KL term).
    """

    model_config = ConfigDict(
        extra="allow",
        frozen=True,
        protected_namespaces=(),
        # Both the canonical field name and its aliases populate the field.
        populate_by_name=True,
    )

    # Core latent parameters
    latent_dim: int | None = Field(default=256, description="Latent dimension (SSOT)")
    beta_kl: float | None = Field(default=1.0, description="KL divergence weight")
    commitment_weight: float | None = Field(default=0.25, description="VQ commitment weight")
    codebook_weight: float | None = Field(default=1.0, description="Codebook loss weight")
    n_embeddings: int | None = Field(default=512, description="Number of VQ embeddings")
    embedding_dim: int | None = Field(default=64, description="Embedding dimension")

    # KL annealing. Aliases keep the YAML spelling (`enable_kl_annealing`,
    # `kl_anneal_start`, `kl_anneal_end`) and the resolver spelling on ONE field.
    anneal_kl_beta: bool | None = Field(
        default=False,
        validation_alias=AliasChoices("anneal_kl_beta", "enable_kl_annealing"),
        description="Anneal KL beta during training (alias: enable_kl_annealing)",
    )
    kl_beta_start: float | None = Field(
        default=0.0,
        validation_alias=AliasChoices("kl_beta_start", "kl_anneal_start"),
        description="Starting KL beta value (alias: kl_anneal_start)",
    )
    kl_beta_end: float | None = Field(
        default=1.0,
        validation_alias=AliasChoices("kl_beta_end", "kl_anneal_end"),
        description="Ending KL beta value (alias: kl_anneal_end)",
    )
    kl_anneal_steps: int | None = Field(
        default=10000, description="Number of steps for KL annealing"
    )

    # Regularization
    use_latent_regularization: bool | None = Field(
        default=True, description="Use latent space regularization"
    )
    latent_regularization_weight: float | None = Field(
        default=0.01, description="Latent regularization weight"
    )

    # Loss type
    latent_loss_type: str | None = Field(
        default="kl_divergence",
        description="Latent loss type: kl_divergence, mmd, wasserstein",
    )
    lambda_kl: float | None = Field(default=0.0, description="KL loss weight")
    lambda_vq: float | None = Field(default=0.0, description="VQ loss weight")
    lambda_commit: float | None = Field(default=0.0, description="Commit loss weight")
    temperature: float | None = Field(default=0.1, description="Temperature for softmax")


class MultiParameterTrainingConfigSchema(BaseModel):
    """One-shot multi-parameter mapping (idea 10).

    Plan: TODO/integration_plan_ulf_cheap_fast_mri.md §10.

    Wires the MultiParameterHead + UncertaintyWeightedMultiTaskLoss +
    Bloch-self-consistency regulariser. Used by
    ``OneShotMultiParameterStrategy``.
    """

    model_config = {"extra": "forbid", "frozen": True}

    parameters: list[str] = Field(
        default_factory=lambda: ["t1", "t2", "pd", "segmentation"],
        description="Heads to estimate from a single multi-contrast acquisition.",
    )
    uncertainty_weighting: bool = Field(
        default=True,
        description="Use Kendall-style learnable uncertainty weighting across heads.",
    )
    bloch_consistency_lambda: float = Field(
        default=0.5,
        ge=0.0,
        description="Weight on the Bloch signal-synthesis consistency loss.",
    )
    contrast_weight: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight on the L1 between the network's own reconstructed contrasts and the "
        "batch's reference_contrasts; needs a network that returns 'contrasts'.",
    )
    lesion_boost: float = Field(
        default=0.0,
        ge=0.0,
        description="Lesion voxels count 1 + lesion_boost times in the map losses; needs a batch "
        "with lesion_mask.",
    )
    likelihood: Literal["none", "gaussian", "laplace"] = Field(
        default="none",
        description="Likelihood of the log map error, scored with the network's <map>_log_var "
        "(model_kwargs.uncertainty). none: the mean absolute log ratio.",
    )
    contrast_dropout: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Probability of withholding each contrast of a training session.",
    )
    withheld_acquisition: list[Literal["b_value", "echo_train"]] = Field(
        default_factory=list,
        description="Columns of acquisition_vector the network reads as 0: values that two sides "
        "of a mixed run state differently for the same scan.",
    )
    scan_policy: ScanPolicySchema | None = Field(
        default=None, description="Compare next-protocol policies in validation."
    )
    scan_agent: ScanAgentSchema | None = Field(
        default=None, description="Learn which scan comes next (SIMULATED patients)."
    )
    partial_truth: bool = Field(
        default=False,
        description="Skip a term where the batch lacks its truth instead of refusing the batch. "
        "An item's has_<name> flag is honoured either way.",
    )
    universal: UniversalMappingSchema | None = Field(
        default=None, description="Further outputs of the universal mapping network."
    )
    n_contrasts: int = Field(
        default=3,
        ge=1,
        description="Number of input contrasts (must match data.multi_contrast.acquisition_params).",
    )


class PnPTrainingConfigSchema(BaseModel):
    """Plug-and-Play / RED training configuration (PR-9)."""

    model_config = {"extra": "forbid", "frozen": True}

    enabled: bool = Field(default=False)
    iterations: int = Field(default=50, ge=1)
    rho: float = Field(default=1.0, gt=0.0, description="ADMM penalty parameter.")
    spectral_norm_iters: int = Field(
        default=1,
        ge=1,
        description="Spectral-norm power-iteration steps per forward (Lipschitz control).",
    )
    denoiser_lipschitz_constant: float = Field(default=1.0, gt=0.0)
    lambda_red: float = Field(
        default=0.05, ge=0.0, description="Weight of the RED prior term in the PnP objective."
    )


class GANSubConfigSchema(StrictSchema):
    """GAN training sub-parameters nested under ``training.gan``.

    Currently carries the progressive-growing GAN controls read by
    ``ProgressiveGANStrategy``. Defined in this module (not ``gan.py``) to
    avoid a circular import: ``gan.py`` already imports from here.

    StrictSchema (extra='forbid', frozen) — now immutable (was silently mutable).
    """

    phase_schedule: list[int] | None = Field(
        default=None,
        description=(
            "Per-phase step counts for progressive-growing GAN fade-in "
            "(e.g. [10000, 20000, 40000]). Entries must be positive; their "
            "sum should approximate training.max_iterations. When omitted, "
            "ProgressiveGANStrategy spreads phases uniformly over max_iterations."
        ),
    )
    progan_gradient_penalty_lambda: float = Field(
        default=10.0,
        ge=0.0,
        description="WGAN-GP gradient-penalty weight for progressive GAN training.",
    )
    beta_tc_weight: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "Outer mixing weight for the β-TC-VAE disentanglement term added "
            "to the generator loss by BetaVAEGANStrategy (the total-correlation "
            "strength itself is set by the model's `beta`)."
        ),
    )


class TrainingStrategyConfigSchema(BaseModel):
    """Central configuration for training strategy selection.

    This is the NEW way to configure training - the `training:` section
    in experiment YAML becomes the single source of truth for strategy dispatch.

    Example:
        training:
          strategy_class: "spectramr.infrastructure.training.strategies.reconstruction.ReconstructionTrainingStrategy"
          lambda_recon: 10.0

        # Multi-stage pipeline example:
        training:
          strategy_class: "pipeline"
          pipeline:
            stages:
              - name: encoder
                model_type: standard_unet
                training_state: { freeze_all: true }
              - name: decoder
                model_type: swin_unet
            routing:
              - from_stage: encoder
                to_stage: decoder
    """

    model_config = {
        "extra": "allow",
        "frozen": True,
        # Several paradigm sub-blocks below live in modules that import
        # from THIS file, so importing them at the top cycles. `defer_build`
        # postpones schema construction until the explicit `model_rebuild()` at
        # the bottom, by which point those modules import cleanly.
        "defer_build": True,
    }  # strategy-specific fields; immutable (CLAUDE.md #4)

    # `training.seed` was one of TWO spellings of one seed, and the one that
    # WON at runtime. Both it and the root `seed:` now name `run.seed`. The
    # shim is load-bearing here rather than cosmetic: this class is
    # `extra="allow"`, so simply deleting the field would let `training.seed`
    # keep parsing, silently, while nothing read it.
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training"))  # type: ignore[arg-type]
    )

    @field_validator("deterministic", mode="before")
    @classmethod
    def _coerce_determinism(cls, value: Any) -> Determinism:
        if isinstance(value, bool):
            from spectramr.domain.exceptions import ConfigurationError

            new = "warn" if value else '"off" (quoted: a bare off is a YAML boolean)'
            raise ConfigurationError(
                f"training.deterministic: {str(value).lower()} is no longer accepted; "
                f"write {new}. The values are off | warn | strict."
            )
        return Determinism.coerce(value)

    @model_validator(mode="before")
    @classmethod
    def _tag_diffusion_paradigm(cls, data: Any) -> Any:
        """Normalise the paradigm tag before the union discriminates on it.

        Two jobs, and neither may swallow a bad value:

        1. **Inject the untagged default.** A discriminated union needs the tag
           PRESENT -- an absent one raises "Unable to extract tag using
           discriminator 'type'", which would make the 75 untagged arms
           unloadable. `setdefault` selects `UnspecifiedParams` for them.
        2. **Normalise retired spellings** via the closed
           `DIFFUSION_PARADIGM_ALIASES` map, so `type: cold_diffusion` reaches
           `ColdParams` rather than dying on an unknown tag.

        Deliberately a closed map, never a fuzzy match: an unrecognised tag must
        still raise with the valid set named (non-negotiable #3). A normaliser
        that coerced anything unfamiliar to a default would reintroduce the
        silent fallback this union exists to remove.

        NOTE this does NOT affect inference routing. `DiffusionTrainingStrategy.resolve_inference_family` accepts
        both spellings directly (#991), so normalisation here cannot silently
        re-route an arm -- that coupling was measured and severed first.
        """
        if not isinstance(data, dict):
            return data
        block = data.get("diffusion")
        if not isinstance(block, dict):
            return data

        tag = block.get("type")
        normalised = DIFFUSION_PARADIGM_ALIASES.get(tag) if isinstance(tag, str) else None
        if normalised is None and "type" in block:
            return data  # tag present and not an alias -- let the union judge it

        updated = dict(block)
        if normalised is not None:
            updated["type"] = normalised
        else:
            updated["type"] = None
        return {**data, "diffusion": updated}

    # REQUIRED: Fully qualified path to strategy class
    strategy_class: str | None = Field(
        default=None,  # Optional for backward compatibility
        description="Fully qualified path to strategy class, e.g. "
        "'spectramr.infrastructure.training.strategies.diffusion.DiffusionTrainingStrategy'",
    )

    # Universal keys that arrive on nearly every arm and ARE read. They were
    # reaching the model through `extra="allow"`, so they carried no type and
    # the ledger classified them as untyped extras -- for `training_mode`, the
    # key 49 call sites dispatch the whole paradigm on.
    #
    # Only the three with readers are declared. `enable_gradient_checkpointing`
    # and `num_workers` had zero readers and are refused at load (removals.py,
    # #1135 / #557). Three more are equally universal -- `batch_size` (401 arms),
    # `enable_mixed_precision` (321), `max_steps` (85) -- and have **zero**
    # readers in `src/`. Declaring those would advertise a
    # knob nothing consumes, which non-negotiable #8 forbids outright; it would
    # also make the audit go quiet about 20 arms that run at a batch size they
    # never asked for and 84 that run at an AMP setting they never asked for.
    # Their fix is a fold onto the canonical path, which changes what those arms
    # compute and so is an owner decision -- issue #887.
    #
    # `enable_mixed_precision` (2026-09-03): the `inprogress/` corpus is drained
    # (238 arms; nine hilbert_mamba arms had declared `false` against a live
    # `optimization.precision.enabled: true` and had been running with AMP on),
    # and the `no_dead_precision_flag` witness reports the spelling on the audit
    # surface. A `raise` rename record is corpus-wide and 84 files under
    # `active/`, `validated/`, `experiments/training/`, `experiments/templates/`
    # and test fixtures still carry the line; a fold cannot cross blocks. Those
    # trees are the owner's to drain, after which the record replaces the witness.
    #
    # Typed `str` rather than an enum on purpose: `SignalDomain` does not
    # contain `feature`, and 471 corpus arms declare `output_domain: feature`.
    # A closed enum here would reject them at load.
    training_mode: str | None = Field(
        default=None,
        description="DEPRECATED: use `strategy_class`; the paradigm is declared by the "
        "strategy class (`StrategyCapabilities.paradigm`). Paradigm key resolved "
        "through `TrainingStrategyFactory.STRATEGY_CLASS_PATHS`.",
    )
    input_domain: str | None = Field(
        default=None,
        description="Domain the model consumes ('image', 'kspace').",
    )
    output_domain: str | None = Field(
        default=None,
        description="Domain the model emits ('image', 'kspace', 'feature').",
    )

    @model_validator(mode="after")
    def _graph_cold_knobs_need_their_reader(self) -> "TrainingStrategyConfigSchema":
        """Refuse the GraphCold-only diffusion knobs on any other strategy (NN8, #960).

        ``degradation`` defaults to None, which GraphCold reads as ``kspace_mask``;
        any declared value is a forward process only GraphCold builds.
        """
        block = self.diffusion
        if block is None:
            return self
        declared = [
            name
            for name, on in (
                (
                    f"degradation: {block.degradation}",
                    block.degradation is not None,
                ),
                ("validation_timestep", block.validation_timestep is not None),
            )
            if on
        ]
        owner = (self.strategy_class or "").rsplit(".", 1)[-1]
        if declared and owner != "GraphColdDiffusionStrategy":
            raise ValueError(
                f"training.diffusion {declared} is read only by GraphColdDiffusionStrategy; "
                f"declare it as training.strategy_class (got {self.strategy_class!r})."
            )
        return self

    # Migrated Top-Level Fields
    epochs: int | None = Field(None, description="Number of training epochs")
    max_iterations: int | None = Field(None, description="Maximum total iterations")
    iteration_budget_scope: Literal["per_rank", "global"] = Field(
        "per_rank",
        description=(
            "Whether max_iterations is a PER-RANK loop bound (default, today's "
            "behaviour) or a GLOBAL budget to be divided by world_size. Declared "
            "because this schema is extra='allow': an undeclared "
            "'iteration_budget_scope: gloabl' is silently swallowed, whereas a "
            "Literal turns the typo into a load-time error. 'global' currently "
            "RAISES -- see pipelines/training_loop.py for why (issue #1163)."
        ),
    )
    max_steps_per_epoch: int | None = Field(None, description="Max steps per epoch")
    task: str | None = Field(None, description="Task type (reconstruction, etc)")
    validate_only: bool = Field(
        False,
        description=(
            "The YAML spelling of `train --validate-only`: one validation pass on the "
            "weights model.checkpoint_path (or --resume) loads, no optimizer step. "
            "Raises without weights to grade."
        ),
    )
    test_pass_only: bool = Field(
        False,
        description=(
            "With `validate_only`: score the held-out test set alone, without the validation "
            "pass before it. `infer --test-split` and `campaign infer` set it unless "
            "`--with-validation` is given. Raises without `validate_only`, without a declared "
            "test set, and on a residual calibration pass."
        ),
    )
    device: str | None = Field(None, description="Device (cuda/cpu)")
    enable_cudnn: bool = Field(
        True,
        description=(
            "If True (default), PyTorch uses cuDNN. False sets "
            "torch.backends.cudnn.enabled=False (and cudnn.benchmark=False), routing "
            "convolutions and RNNs to PyTorch's native CUDA kernels: slower and may use "
            "more memory. Meant for isolating cuDNN-specific faults or nondeterminism."
        ),
    )
    deterministic: Determinism = Field(
        Determinism.OFF,
        description=(
            "off | warn | strict. off (default): the cuDNN autotuner runs (faster, not "
            "bitwise reproducible). warn: cudnn.deterministic, no autotuner and "
            "use_deterministic_algorithms(warn_only=True). strict: a non-deterministic op "
            "raises and CUBLAS_WORKSPACE_CONFIG=:4096:8 is required. Booleans are rejected; "
            'quote "off" in YAML.'
        ),
    )
    output_dir: str | None = Field(None, description="Output directory")

    # Diffusion-curriculum learning knobs (Phase 8 promotion from the
    # diffusion sub-schema). Real experiment YAMLs set these at the
    # training top level (see e.g. experiment_11_kspace_cold_diffusion),
    # so they belong here for validation rather than being silently
    # accepted via ``extra="allow"``. The diffusion strategy reads them
    # via ``self.config.training.curriculum_*`` -- no code change needed.
    curriculum_start_timestep: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Starting maximum timestep for diffusion curriculum (light "
            "degradation). When None the strategy defaults to no curriculum."
        ),
    )
    curriculum_ramp_rate: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Timesteps added per iteration for diffusion curriculum "
            "(e.g. 0.01 means 10 steps per 1000 iterations). When None "
            "the strategy defaults to no curriculum."
        ),
    )
    # Flat knobs harvested from the retired paradigm schemas; None = the reader's own default.
    timestep_sampling_strategy: Literal["uniform", "importance", "balanced_high_t"] | None = Field(
        default=None,
        description="Training timestep sampler; None reads as 'uniform'.",
    )
    sampling_steps: int | None = Field(
        default=None,
        ge=1,
        le=10000,
        description="Top-level reverse-diffusion stride the config-health check bounds by T.",
    )
    field_strength_conditioning: bool | None = Field(
        default=None,
        description="tissue_diffusion_pretrain: field-strength conditioning; None reads as True.",
    )

    # ✅ NEW: Paradigm-specific sub-sections (moved from top-level)
    # These are now nested under training to organize strategy-specific parameters
    diffusion: DiffusionParadigmParams | None = Field(
        default=None,
        description=(
            "Which generative paradigm trains this arm, and its parameters. "
            "Discriminated on `type`; an unknown tag raises with the valid set "
            "named. Omitting `type` selects the transitional UnspecifiedParams."
        ),
    )
    latent: LatentTrainingConfigSchema | None = Field(
        default=None,
        description="Latent/VAE-specific training parameters (for vae/vqvae training modes)",
    )
    # Typed mounts: unmounted, `training.flow:` would be absorbed by `extra="allow"` as a raw dict.
    flow: "FlowConfig | None" = Field(
        default=None,
        description="Flow-matching / rectified-flow parameters (training_mode: flow)",
    )
    rectified_flow: "RectifiedFlowConfig | None" = Field(
        default=None,
        description="Reflow schedule of the rectified_flow strategy (absent: the schema defaults)",
    )
    motion: "MotionConfig | None" = Field(
        default=None,
        description="Motion-correction parameters (training_mode: motion)",
    )
    federated_config: "FederatedConfig | None" = Field(
        default=None,
        description="Federated-learning parameters (training_mode: federated)",
    )
    # `training.vae` was read by unified_vae.py but never DECLARED, so
    # extra='allow' admitted it as a raw dict and every `getattr` against it
    # returned None (audit 2026-07-18). Declaring it makes the block validate
    # and turns attribute access into a real read (pitfall #15).
    vae: LatentTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "VAE-specific training parameters. Same schema as `latent`; "
            "`training.vae` takes precedence where both are present."
        ),
    )
    multi: MultiTrainingConfigSchema | None = Field(
        default=None,
        description="Multi-stage training (cascaded/stitched models with DAG flow)",
    )
    fine_tune: FineTuneSchema | None = Field(
        default=None,
        description=(
            "Fine-tune from model.checkpoint_path; anchor adds the EWC / L2-SP penalty "
            "toward the parent's weights (base train_step only)."
        ),
    )
    geomamba_ulf: GeoMambaULFTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "GeoMamba-ULF paradigm parameters (metric SFC, FiLM contrast embedding, "
            "physical unwarp composition, topology losses). Used when "
            "training.strategy_class resolves to GeoMambaULFStrategy."
        ),
    )
    levy_denoising: LevyDenoisingTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "Conditional alpha-stable denoising parameters (noise law, noise range, "
            "validation sampler). Required by LevyDenoisingStrategy."
        ),
    )
    tall_sr: TALLSRTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "TALL-SR paradigm parameters (differentiable locality regulariser). "
            "Read by ReconstructionTrainingStrategy when model_type is tall_sr."
        ),
    )
    ssdu: SSDUTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "Self-supervised SSDU reconstruction strategy sub-block (Lambda/Theta "
            "k-space split). Used by the ssdu strategy."
        ),
    )
    kspace_inr: KSpaceINRTrainingConfigSchema | None = Field(
        default=None,
        description="Per-slice SIREN k-space fit knobs; required by training_mode kspace_inr.",
    )
    calibrated_qmap: CalibratedQMapConfigSchema | None = Field(
        default=None,
        description="Gain model of CalibratedQMapStrategy (gain_mode, series_gain, "
        "contrast_dropout, gain_ratio_prior); required by training_mode calibrated_qmap and "
        "refused under any other strategy.",
    )
    disentangled: DisentangledConfigSchema | None = Field(
        default=None,
        description="Bloch-render and gradient knobs of DisentangledTrainingStrategy; refused "
        "under any other strategy, and omitted for the field defaults.",
    )
    disentangled_diffusion: DisentangledDiffusionConfigSchema | None = Field(
        default=None,
        description="Inline loss weights of DisentangledDiffusionStrategy; refused under any "
        "other strategy, and omitted for the field defaults.",
    )
    guided_sr: GuidedSRConfigSchema | None = Field(
        default=None,
        description="Reference sampling and inline loss weights of GuidedSuperResolutionStrategy; "
        "refused under any other strategy, and omitted for the field defaults.",
    )
    equivariant_imaging: TrainingConfigEquivariantImaging | None = Field(
        default=None,
        description=(
            "Equivariant Imaging (EI) self-supervised reconstruction sub-block "
            "(group, alpha_equivariance, robust_correction). Used when the "
            "strategy_class resolves to EquivariantImagingStrategy "
            "(equivariant_imaging / robust_ei)."
        ),
    )
    ambient: AmbientTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "Ambient Diffusion sub-block (theta_fraction, ambient_weight, "
            "denoise_weight). Used when the strategy_class resolves to "
            "AmbientDiffusionStrategy (ambient_diffusion); the SSDU Λ/Θ split "
            "lifted onto a diffusion prior."
        ),
    )
    low_rank_sparse: LowRankSparseTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "Low-rank + sparse (RPCA) decomposition hyperparameters "
            "(tau_low_rank, tau_sparse, lambda_nuclear, lambda_sparse, "
            "lambda_consistency). Read by LowRankSparseStrategy at "
            "construction. When omitted, the strategy uses the documented "
            "defaults that equal its historical hard-coded values."
        ),
    )
    teichmuller: TeichmullerTrainingConfigSchema | None = Field(
        default=None,
        description=(
            "Teichmüller cold-diffusion schedule-head + Beltrami-endpoint "
            "parameters (r_max, spatial_size, n_steps, lambda_teichmuller, "
            "mu_t_max, lambda_degrade). Read by "
            "TeichmullerColdDiffusionStrategy at construction time, which "
            "RAISES when the block is absent (no silent fallback)."
        ),
    )

    # Phase 3 (2026-05-22) — progressive-growing GAN controls. Read by
    # ProgressiveGANStrategy via ``config.training.gan.phase_schedule``.
    gan: GANSubConfigSchema | None = Field(
        default=None,
        description=(
            "GAN training sub-parameters (progressive-growing phase schedule, "
            "GP weight). Used when training.strategy_class resolves to "
            "ProgressiveGANStrategy."
        ),
    )

    # v6.1 — multi-parameter mapping (integration plan §10)
    multi_parameter: MultiParameterTrainingConfigSchema | None = Field(
        default=None,
        description="One-shot multi-parameter mapping (T1/T2/PD/segmentation) configuration.",
    )

    # v6.1 — Plug-and-Play / RED (PR-9)
    pnp: PnPTrainingConfigSchema | None = Field(
        default=None,
        description="Plug-and-Play / RED ADMM iterates with spectral-norm-bounded denoiser.",
    )
    distillation: DistillationTrainingConfigSchema | None = Field(
        default=None,
        description="Teacher-student distillation: the frozen teacher's checkpoint.",
    )

    # MICCAI MRIxFields2026 — encode-once/render-anywhere cross-field translation
    # (B-3.8 / B-1.9). Read by CrossFieldTranslationStrategy via
    # ``config.training.cross_field``.
    cross_field: CrossFieldConfig | None = Field(
        default=None,
        description=(
            "Cross-field translation knobs (latent-cycle weight, contrast "
            "conditioning) for CrossFieldTranslationStrategy."
        ),
    )
    field_cocycle: FieldCocycleConfig | None = Field(
        default=None,
        description=(
            "Cocycle-consistent unified cross-field operator knobs (reference field, "
            "cocycle/identity/adversarial weights, triple sampling) for "
            "FieldCocycleTranslationStrategy (idea 4.2, Task 3)."
        ),
    )
    field_flow: FieldFlowConfig | None = Field(
        default=None,
        description=(
            "Neural-ODE field-flow knobs (integration steps/solver, straightness "
            "weight) for FieldFlowStrategy (B-3.1)."
        ),
    )
    field_bridge: FieldBridgeConfig | None = Field(
        default=None,
        description=(
            "Field-conditioned Schrödinger-bridge knobs (entropic noise scale, "
            "sampler steps) for FieldBridgeStrategy (B-3.3)."
        ),
    )
    disentangled_vae: DisentangledVAEConfig | None = Field(
        default=None,
        description="Physics-axis source for DisentangledVAETrainingStrategy.",
    )
    segmentation: SegmentationConfig | None = Field(
        default=None, description="Input normalisation and class names for SegmentationStrategy."
    )
    cycle_bloch: CycleBlochConfig | None = Field(
        default=None,
        description=(
            "Cycle-Bloch backward operator (bloch_fixed | ulf_forward) and its ULF "
            "sequence for CycleBlochStrategy."
        ),
    )
    ulf_map: UlfMapConfig | None = Field(
        default=None,
        description=(
            "Ultra-low-field physics-noise MAP knobs (source field, Hoult sigma "
            "floor) for UlfMapStrategy (B-2.1); ADMM iters/rho/denoiser come from "
            "training.pnp."
        ),
    )
    heteroscedastic_ulf: HeteroscedasticULFConfig | None = Field(
        default=None,
        description=(
            "Heteroscedastic ULF restoration knobs (Hoult sigma floor + variance-"
            "prior weight) for HeteroscedasticULFStrategy (B-2.9)."
        ),
    )
    field_cold_diffusion: FieldColdDiffusionConfig | None = Field(
        default=None,
        description=(
            "Field-degradation cold-diffusion knobs (steps + low-pass cutoff range) "
            "for FieldColdDiffusionStrategy (B-2.4)."
        ),
    )
    field_guided_diffusion: FieldGuidedDiffusionConfig | None = Field(
        default=None,
        description=(
            "Continuous-field classifier-free-guidance diffusion knobs (timesteps, "
            "schedule, guidance_prob/scale) for FieldGuidedDiffusionStrategy (B-3.5)."
        ),
    )
    ulf_dps: UlfDpsConfig | None = Field(
        default=None,
        description=(
            "ULF-consistent diffusion-posterior-sampling knobs (likelihood_weight, "
            "sampling_steps) for UlfDpsStrategy (B-2.2)."
        ),
    )
    generative_refiner: GenerativeRefinerConfig | None = Field(
        default=None,
        description=(
            "Generative-iterative refiner knobs (timesteps, sampling_steps, "
            "guidance_weight, forward_operator) for GenerativeRefinerStrategy — the "
            "shared Track-A chassis that generalizes the b22 ulf_dps ceiling-break "
            "(MRIxFields2026 saturation work). guidance_weight=0 is the one-knob ablation."
        ),
    )
    field_conditioned_inr: FieldConditionedINRConfig | None = Field(
        default=None,
        description=(
            "Field-conditioned SIREN-INR super-resolution knobs "
            "(use_field_conditioning, lambda_l1) for FieldConditionedINRStrategy (B-2.8)."
        ),
    )
    monotone_field: MonotoneFieldConfig | None = Field(
        default=None,
        description=(
            "Monotone field-ordered generator knobs (lambda_l1, lambda_monotone) for "
            "MonotoneFieldStrategy (B-2.6); enforce_monotone lives on model_kwargs."
        ),
    )
    ulf_redegrad_tta: UlfReDegradationTTAConfig | None = Field(
        default=None,
        description=(
            "Re-degradation-consistency test-time-adaptation knobs (adaptation_steps/lr, "
            "consistency_weight) for UlfReDegradationTTAStrategy (B-2.10)."
        ),
    )
    ulf_lowpass: UlfLowpassConfig | None = Field(
        default=None,
        description=(
            "Cutoff of the ULF low-pass forward operator A shared by ulf_map, ulf_dps, "
            "ulf_redegrad_tta and generative_refiner (field_lowpass); those strategies "
            "raise when it is absent."
        ),
    )
    quality_matching: QualityMatchingConfig | None = Field(
        default=None,
        description=(
            "HQ->LQ quality-matched degradation synthesis (axes, target, fit budget) "
            "for QualityMatchingStrategy. Declared optional, so consumers MUST test "
            "`is not None` -- hasattr on a declared optional is always True."
        ),
    )
    degradation_policy: DegradationPolicyConfig | None = Field(
        default=None,
        description="Axes, descriptors and learning rule of the degradation picker (QualityMatchingStrategy).",
    )
    field_fno: FieldFNOConfig | None = Field(
        default=None,
        description=(
            "Field-conditioned spectral transfer operator (FNO) knobs (lambda_l1) for "
            "FieldFNOStrategy (B-1.6/3.7); field_token_enable lives on model_kwargs."
        ),
    )
    bloch_field: BlochFieldConfig | None = Field(
        default=None,
        description=(
            "Bloch quantitative-parameter-bottleneck knobs (lambda_l1) for "
            "BlochFieldStrategy (B-1.8); use_field_dispersion lives on model_kwargs."
        ),
    )
    phase_contrast: PhaseContrastFlowConfig | None = Field(
        default=None,
        description=(
            "Mechanics for PhaseContrastFlowStrategy (regime mri_flow). The "
            "physics (venc, encoding scheme, flux masks) lives on "
            "data.phase_contrast; the weights on losses.physics.lambda_*. NOT "
            "flow matching — that is `flow` / FlowConfig."
        ),
    )
    perfusion_kinetic: PerfusionKineticConfig | None = Field(
        default=None,
        description=(
            "Mechanics for PerfusionKineticMappingStrategy (regime "
            "mri_perfusion). The physics (time axis, AIF source, kinetic model) "
            "lives on data.perfusion; the weights on losses.physics.lambda_*."
        ),
    )
    mrs_quantification: MRSQuantificationConfig | None = Field(
        default=None,
        description=(
            "Mechanics for MRSQuantificationStrategy (regime mri_spectroscopy). "
            "The physics (FID length, dwell time, resonance count, signal model) "
            "lives on data.spectroscopy; the weights on losses.physics.lambda_*."
        ),
    )
    bloch_synth: BlochSynthConfig | None = Field(
        default=None,
        description=(
            "Cross-field relaxometry inversion + Bloch resynthesis knobs (source "
            "contrasts, dispersion bounds, seg/source/dispersion weights, segmenter "
            "backend) for BlochSynthesisStrategy (idea 2.1, Task 1)."
        ),
    )
    steerable_synthesis: SteerableSynthesisConfig | None = Field(
        default=None,
        description=(
            "Steerable C_4-equivariant synthesis knobs (lambda_l1) for "
            "SteerableSynthesisStrategy (B-1.4); use_equivariance lives on model_kwargs."
        ),
    )
    doob_bridge: DoobBridgeConfig | None = Field(
        default=None,
        description=(
            "Doob h-transform 7T diffusion-bridge knobs (timesteps/beta_schedule/"
            "sampling_steps/strength/h_scale/eta) for DoobBridgeStrategy (B-1.10)."
        ),
    )
    confluence: ConfluenceConfig | None = Field(
        default=None,
        description=(
            "Cross-source confluence (Fréchet-mean consensus) knobs (lambda_consensus, "
            "contrast_conditioning) for ConfluenceStrategy (B-1.1); needs "
            "data.mrixfields_pairing_policy='multi_source'."
        ),
    )
    brenier_synthesis: BrenierSynthesisConfig | None = Field(
        default=None,
        description=(
            "Source-conditioned Brenier OT-map knobs (lambda_l1) for BrenierSynthesisStrategy "
            "(B-1.5); enforce_convexity lives on model_kwargs."
        ),
    )
    mccann_field_path: McCannFieldPathConfig | None = Field(
        default=None,
        description=(
            "McCann single-potential field-path knobs (lambda_l1) for McCannFieldPathStrategy "
            "(B-3.9); enforce_convexity lives on model_kwargs."
        ),
    )
    fisher_rao_geodesic: FisherRaoGeodesicConfig | None = Field(
        default=None,
        description=(
            "Fisher-Rao geodesic translation knobs (lambda_l1) for FisherRaoGeodesicStrategy "
            "(B-3.4); use_fisher_rao_geometry lives on model_kwargs."
        ),
    )
    lora_modulation: LoRAModulationConfig | None = Field(
        default=None,
        description=(
            "Continuous low-rank modulation knobs (lambda_l1) for LoRAModulationStrategy "
            "(B-3.6); lora_rank (the compliance bound) lives on model_kwargs."
        ),
    )
    koopman_field: KoopmanFieldConfig | None = Field(
        default=None,
        description=(
            "Koopman cross-field propagator knobs (lambda_l1, lambda_recon) for "
            "KoopmanFieldStrategy (B-3.10); use_koopman_semigroup + koopman_dim live on "
            "model_kwargs."
        ),
    )
    scattering_besov: ScatteringBesovConfig | None = Field(
        default=None,
        description=(
            "Scattering-Besov detail-prior knobs (lambda_scatter + filterbank shape) for "
            "ScatteringBesovStrategy (B-1.3); lambda_scatter=0 is the L1-only control."
        ),
    )
    recoverability_vib: RecoverabilityVIBConfig | None = Field(
        default=None,
        description=(
            "Deep-VIB recoverability-ceiling knobs (beta = IB rate budget) for "
            "RecoverabilityVIBStrategy (B-2.3); latent_channels lives on model_kwargs."
        ),
    )
    cartoon_texture_safe: CartoonTextureSafeConfig | None = Field(
        default=None,
        description=(
            "Cartoon-texture (BV/G) hallucination-confinement knobs (lambda_ct + ROF/texture "
            "shape) for CartoonTextureSafeStrategy (B-2.5); lambda_ct=0 is the L1-only control."
        ),
    )
    field_wiener: FieldWienerConfig | None = Field(
        default=None,
        description=(
            "Field-dependent spectral Wiener knobs (lambda_l1) for FieldWienerStrategy (B-2.7); "
            "use_field_noise (the field-dependent-noise one-knob) lives on model_kwargs."
        ),
    )
    multi_echo_b0_fit: MultiEchoB0FitConfig | None = Field(
        default=None,
        description=(
            "Physics-in-the-loop multi-echo B0 fit knobs (t_shift, gamma, lambda_field) for "
            "MultiEchoB0FitStrategy (audit 2026-07 I1); the analytic fit is the SSOT "
            "infrastructure.physics.b0_mapping.map_b0, graded in Hz with B0FieldRMSE. This is the "
            "real B0 estimator; B0MappingStrategy is deformable registration, not a field fit."
        ),
    )
    certified_robustness: CertifiedRobustnessConfig | None = Field(
        default=None,
        description=(
            "Certified-robust reconstruction knobs (A-8.3 CertRob) for "
            "CertifiedRobustnessStrategy: lambda_lipschitz (the one-knob), target_sigma, "
            "n_power_iterations + adversarial knobs (epsilon, attack_steps, ...)."
        ),
    )
    sparse_frame: SparseFrameConfig | None = Field(
        default=None,
        description=(
            "Sparsifying-frame coherence-optimisation knobs (A-6.5 SCO-Frame) for "
            "SparseFrameStrategy: lambda_coherence (the one-knob) + lambda_parseval (tightness)."
        ),
    )

    # 2026-06 knob-wiring batch: typed sub-blocks for strategies whose loss
    # weights / physics constants were previously hardcoded class attributes or
    # read via getattr against extra="allow" (silent no-op, pitfall #15).
    qsm_pipeline: QSMPipelineTrainingConfigSchema | None = Field(
        default=None,
        description="QSM differentiable-pipeline loss weights (lambda_field/chi/tv/...).",
    )

    # 2026-08 knob-wiring batch: the unfinished tail of the above. These four
    # blocks had NO schema at all, so `extra="allow"` stored them as raw dicts
    # and every `getattr(cfg, knob, default)` in the strategy returned the
    # DEFAULT -- discarding what the arm declared. Two of them were an
    # ablation's only axis; see strategy_knobs_2026_08 for the measurement.
    spatiotemporal_adaptive_sfc_recon: SpatiotemporalAdaptiveSFCReconTrainingConfigSchema | None = (
        Field(
            default=None,
            description="4-D Beltrami weights for spatiotemporal fMRI recon (lambda_mu/lambda_t).",
        )
    )
    beltrami_epi_distortion: BeltramiEPIDistortionTrainingConfigSchema | None = Field(
        default=None,
        description="EPI distortion knobs (t_esp echo spacing, lambda_mu).",
    )
    adaptive_sfc_hssc: AdaptiveSFCHSSCTrainingConfigSchema | None = Field(
        default=None,
        description="Beltrami-SFC block geometry and loss weights (grid_size/lambda_*).",
    )
    conformal_diffusion_recon: ConformalDiffusionReconTrainingConfigSchema | None = Field(
        default=None,
        description="Conformal diffusion recon noise range and DC strength.",
    )
    conformal_mrf_dictless_recon: ConformalMRFDictlessReconTrainingConfigSchema | None = Field(
        default=None,
        description="Dictionary-free MRF conformality weight (lambda_conformality).",
    )
    crlb_mrf_pulse_design: CRLBMRFPulseDesignTrainingConfigSchema | None = Field(
        default=None,
        description="CRLB MRF pulse-design Beltrami weight (lambda_beltrami).",
    )
    cross_scanner_mrf_harmonisation: CrossScannerMRFHarmonisationTrainingConfigSchema | None = (
        Field(
            default=None,
            description="Cross-scanner MRF time-reparam anchor weight (lambda_anchor).",
        )
    )
    bloch_equivariant_translation: BlochEquivariantTranslationTrainingConfigSchema | None = Field(
        default=None,
        description="ULF->HF Bloch sequence constants and equivariance weights.",
    )
    ib_active_acquisition: IBActiveAcquisitionTrainingConfigSchema | None = Field(
        default=None,
        description="Information-bottleneck active-acquisition beta and mode.",
    )
    riemannian_bloch_diffusion: RiemannianBlochDiffusionTrainingConfigSchema | None = Field(
        default=None,
        description="Riemannian Bloch manifold-diffusion knobs (t_min/t_max/cache).",
    )
    privileged: PrivilegedLearningTrainingConfigSchema | None = Field(
        default=None,
        description="Privileged-distillation loss weights and curriculum.",
    )
    dtn2s: DTN2STrainingConfigSchema | None = Field(
        default=None, description="DTN2S mask receptive window."
    )
    scoring_ladder: ScoringLadderConfigSchema | None = Field(
        default=None,
        description=(
            "The cohort mask process an upstream baseline is validated on "
            "(spectramr_baselines UpstreamProcessStrategy)."
        ),
    )

    # Specs that already EXISTED but were never mounted -- `BYPASSED_BLOCKS` in
    # tests/unit/config/test_knob_behaviour.py was their inventory. Each was
    # written, reviewed and correct, and zero percent of it executed. Annotated
    # as strings because their modules import from this one; resolved by the
    # `model_rebuild()` at the bottom.
    se3_equivariant_navigator: "SE3NavigatorConfig | None" = Field(
        default=None, description="SE(3)-equivariant navigator knobs."
    )
    phase_steganography: "PhaseSteganographyConfig | None" = Field(
        default=None, description="VF phase-domain steganographic marker."
    )
    bloch_ode: "BlochODEConfig | None" = Field(
        default=None, description="VF spin-history (through-plane Bloch ODE) corruption."
    )
    null_space_erasure: "NullSpaceErasureConfig | None" = Field(
        default=None, description="VF null-space marker erasure at inference."
    )
    twin_dps: "TwinDPSConfig | None" = Field(
        default=None, description="Twin diffusion-posterior-sampling knobs."
    )
    ib_vf: "IBVFConfig | None" = Field(
        default=None, description="Information-bottleneck virtual-fiducial knobs."
    )
    hamiltonian_acquisition: HamiltonianAcquisitionConfig | None = Field(
        default=None, description="Hamiltonian acquisition potential/integrator knobs."
    )
    bloch_manifold_dps: "BlochManifoldDPSConfig | None" = Field(
        default=None, description="Bloch-manifold DPS pulse/parameter-bound knobs."
    )
    equivariance_conformal: "EquivarianceConformalConfig | None" = Field(
        default=None, description="Equivariance conformal-calibration knobs."
    )
    phys_residual_conformal: "PhysResidualConformalConfig | None" = Field(
        default=None, description="Physics-residual conformal (PR-CC) calibration knobs."
    )
    acq_hypernetwork: "AcqHypernetworkConfig | None" = Field(
        default=None, description="LCAH hypernetwork width, depth and Lipschitz knobs."
    )
    paired_synthesis: "PairedSynthesisConfig | None" = Field(
        default=None, description="PairedSynthesisStrategy (PMPS Stage C) knobs."
    )
    hardware_warp_calibration: "HardwareWarpCalibrationConfig | None" = Field(
        default=None, description="HardwareWarpCalibrationStrategy knobs."
    )
    corruption_calibration: "CorruptionCalibrationConfig | None" = Field(
        default=None, description="CorruptionCalibrationStrategy (PMPS Stage B) knobs."
    )
    data_efficiency_harness: "DataEfficiencyHarnessConfig | None" = Field(
        default=None, description="DataEfficiencyHarnessStrategy (PMPS Stage D) knobs."
    )
    dispersion_bloch_ae: "DispersionBlochAEConfig | None" = Field(
        default=None, description="DL-BAE pool count, fields and loss weights."
    )
    qspace_diffusion: QSpaceDiffusionTrainingConfigSchema | None = Field(
        default=None,
        description="q-space diffusion SH-regularisation knobs (sh_max_order/lambda_*).",
    )
    slice_to_volume: SliceToVolumeTrainingConfigSchema | None = Field(
        default=None,
        description="Slice-to-volume through-plane / orthogonal consistency weights.",
    )
    spatiotemporal_mrf_recon: SpatiotemporalMRFReconTrainingConfigSchema | None = Field(
        default=None,
        description="Spatiotemporal MRF recon Beltrami regularisation weights (lambda_mu/nu).",
    )
    trajectory_recon: TrainingConfigTrajectoryRecon | None = Field(
        default=None,
        description="Spiral trajectory-recovery knobs (exp_vf_35): supervised Δk vs "
        "measured deviation, GIRF param dim, no-grad sharpness diagnostic.",
    )
    riemannian_mrf_diffusion: RiemannianMRFDiffusionTrainingConfigSchema | None = Field(
        default=None,
        description="Riemannian MRF diffusion noise-scale bounds (sigma_min/max).",
    )
    score_field_tomography: ScoreFieldTomographyTrainingConfigSchema | None = Field(
        default=None,
        description="Score-field-tomography noise-scale + conditioning knobs.",
    )
    synthetic_pathology_aug: SyntheticPathologyAugTrainingConfigSchema | None = Field(
        default=None,
        description="Synthetic-pathology augmentation probability + lesion-loss weights.",
    )
    inverse_bloch_phase: InverseBlochPhaseTrainingConfigSchema | None = Field(
        default=None,
        description="Inverse-Bloch phase-residual smoothness weight.",
    )
    spin_sde: SpinSDETrainingConfigSchema | None = Field(
        default=None,
        description="Continuous-time Spin SDE integration + loss-weight knobs.",
    )
    cortical_conformal_fmri_recon: CorticalConformalFMRIReconTrainingConfigSchema | None = Field(
        default=None,
        description="Cortical-conformal fMRI recon curvature-regularisation weight.",
    )
    riemannian_dfc_diffusion: RiemannianDFCDiffusionTrainingConfigSchema | None = Field(
        default=None,
        description="Riemannian dynamic-FC diffusion noise-scale bounds.",
    )
    hrf_manifold_diffusion: HRFManifoldDiffusionTrainingConfigSchema | None = Field(
        default=None,
        description="HRF-manifold diffusion noise-scale bounds.",
    )
    mri_slam: MRISLAMTrainingConfigSchema | None = Field(
        default=None,
        description="MRI-SLAM loss weights + trajectory-delta optimizer LR.",
    )
    scan_world: ScanWorldTrainingConfigSchema | None = Field(
        default=None,
        description="Scan world model: the blocks it reads and the shares of its reading orders.",
    )
    dino: DinoTrainingConfigSchema | None = Field(
        default=None,
        description="DINO self-distillation knobs (teacher EMA, temperatures, centre, crops).",
    )
    contrastive: ContrastiveTrainingConfigSchema | None = Field(
        default=None, description="SimCLR NT-Xent knobs (temperature, projection width)."
    )
    mae: MAEPretrainingTrainingConfigSchema | None = Field(
        default=None,
        description="Masked-autoencoder pretraining knobs (mask_ratio/mask_domain).",
    )
    schrodinger_bridge: SchrodingerBridgeTrainingConfigSchema | None = Field(
        default=None,
        description="Schrodinger-bridge Bloch-manifold penalty weight + cache resolution.",
    )
    ttt: TTTTrainingConfigSchema | None = Field(
        default=None,
        description="Test-time-training adaptation knobs (steps/lr/consistency_weight).",
    )
    vf_consistency_distillation: VFConsistencyDistillationTrainingConfigSchema | None = Field(
        default=None,
        description="VF consistency-distillation knobs (beta0/ema_decay/...).",
    )

    tto: "TTOConfig | None" = Field(
        default=None,
        description=(
            "Test-Time Optimization parameters (TV / DC weights, translation / "
            "rotation bounds, inner-loop LR + num_steps). Read by ``TTOTrainingStrategy``; "
            "omitted means the ``TTOConfig`` defaults."
        ),
    )

    spectra_tta: "SpectraTTAConfig | None" = Field(
        default=None,
        description=(
            "SPECTRA test-time-adaptation parameters (consistency weight, "
            "inner-loop steps + LR, freeze_backbone). Read by "
            "``SpectraTestTimeAdaptationStrategy``; omitted means the "
            "``SpectraTTAConfig`` defaults."
        ),
    )

    operator_id: "OperatorIDConfig | None" = Field(
        default=None,
        description=(
            "Operator-identification parameters (mode_dictionary, bch_order, "
            "krylov_dim, covariance_rank, mmd_weight, ...). Read by "
            "``OperatorIdBCHTrainingStrategy``; omitted means the "
            "``OperatorIDConfig`` defaults."
        ),
    )

    meta_learning: "MetaLearningConfig | None" = Field(
        default=None,
        description=(
            "Inner-loop knobs of the meta-learning strategy (inner_lr, "
            "num_inner_steps, first_order). The only home the strategy reads."
        ),
    )

    # [CONFIG FIX] Detection thresholds and debug settings (strategy-agnostic, used by strategies)
    mask_saturation_threshold: float | None = Field(
        default=None,
        description="Mask saturation threshold (default 0.95): warn if mean(mask) > this value",
    )
    identity_collapse_threshold: float | None = Field(
        default=None,
        description="Identity collapse threshold (default 0.01): warn if model≈target from early training",
    )
    early_training_steps: int | None = Field(
        default=None,
        description="Number of initial steps for strict identity collapse check (default 500)",
    )
    mask_coverage_tolerance: float | None = Field(
        default=None,
        description="Mask coverage tolerance (default 0.1) for k-space diagnostics",
    )
    # Note: debug_log_steps and anomaly_check_interval are in logging schema


# ---------------------------------------------------------------------------
# Deferred sub-block references (see `defer_build` on TrainingStrategyConfigSchema).
#
# `se3_navigator`, `vf_advanced`, `bloch_manifold_dps`, `acq_hypernetwork`,
# `dispersion_bloch_ae` and
# `equivariance_conformal` each import from this module for a DIFFERENT class in
# the same file, so a top-level import would cycle. The knob classes themselves
# are cycle-free: import them here, once every class in this module exists, and
# resolve the string annotations.
#
# This MUST precede `StageEnvironmentSchema.model_rebuild()` below: that call
# references `TrainingStrategyConfigSchema` and so forces its schema to build,
# which `defer_build` would otherwise have postponed past this point.
from .acq_hypernetwork import AcqHypernetworkConfig  # noqa: E402
from .bloch_manifold_dps import BlochManifoldDPSConfig  # noqa: E402
from .bloch_ode import BlochODEConfig  # noqa: E402
from .dispersion_bloch_ae import DispersionBlochAEConfig  # noqa: E402
from .equivariance_conformal import EquivarianceConformalConfig  # noqa: E402
from .federated import FederatedConfig  # noqa: E402
from .flow import FlowConfig  # noqa: E402
from .hardware_warp import HardwareWarpCalibrationConfig  # noqa: E402
from .meta_learning import MetaLearningConfig  # noqa: E402
from .motion import MotionConfig  # noqa: E402
from .null_space_erasure import NullSpaceErasureConfig  # noqa: E402
from .operator_id import OperatorIDConfig  # noqa: E402
from .phase_steganography import PhaseSteganographyConfig  # noqa: E402
from .phys_residual_conformal import PhysResidualConformalConfig  # noqa: E402
from .pmps_blocks import (  # noqa: E402
    CorruptionCalibrationConfig,
    DataEfficiencyHarnessConfig,
    PairedSynthesisConfig,
)
from .rectified_flow import RectifiedFlowConfig  # noqa: E402
from .se3_navigator import SE3NavigatorConfig  # noqa: E402
from .spectra_tta import SpectraTTAConfig  # noqa: E402
from .tto import TTOConfig  # noqa: E402
from .vf_advanced import IBVFConfig, TwinDPSConfig  # noqa: E402

TrainingStrategyConfigSchema.model_rebuild()


# Resolve forward references for Multi-Stage components that depend back on base.py
StageEnvironmentSchema.model_rebuild(
    _types_namespace={"TrainingStrategyConfigSchema": TrainingStrategyConfigSchema}
)

__all__ = [
    "DEFAULT_COLD_DEGRADATION",
    "resolve_cold_degradation",
]
