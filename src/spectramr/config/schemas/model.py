"""Model configuration schema.

This module contains model architecture-related configuration including
model type, architecture parameters, and component definitions.

TRELLIS-specific configurations have been extracted to trellis.py for clarity.
"""

from typing import Any

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from spectramr.config.validation_constants import (
    VALID_INPUT_TYPES,
    VALID_KAN_TYPES,
)

from .base import EncoderDecoderDefinitionSchema
from .conditioning import ConditioningConfig
from .initialization import InitializationConfigSchema
from .model_type_validation import validate_model_type as _validate_model_type
from .renames import reject_renamed_keys
from .trellis import TrellisConfigSchema, TrellisVAEConfigSchema
from .warm_start import WarmStartConfigSchema

__all__ = [
    "ConditioningConfig",
    "InitializationConfigSchema",
    "ModelComponentSchema",
    "ModelConfigSchema",
    "TrellisConfigSchema",
    "TrellisVAEConfigSchema",
    "WarmStartConfigSchema",
    "COIL_AGNOSTIC_BACKBONES",
    "is_coil_agnostic_backbone",
    "is_kspace_cold_diffusion",
]


def is_kspace_cold_diffusion(model_type: object) -> bool:
    """Whether ``model.model_type`` names a k-space cold-diffusion model (the strategy's test)."""
    return "kspace_cold_diffusion" in str(model_type or "").lower()


#: ``backbone_type`` values that run on any even coil-image width with one parameter tree.
#: The one owner: the backbone registration reads it, and the load-time refusal of coil
#: dropout / ``eval_keep`` reads it without importing ``spectramr.models``.
COIL_AGNOSTIC_BACKBONES: frozenset[str] = frozenset({"sense_combined_unet"})


def is_coil_agnostic_backbone(backbone_type: object) -> bool:
    """Whether ``model_kwargs.backbone_type`` names a coil-agnostic backbone; absent is not."""
    return backbone_type in COIL_AGNOSTIC_BACKBONES


class ModelComponentSchema(BaseModel):
    """Generic component configuration (generator/discriminator/etc.)."""

    model_config = {"protected_namespaces": (), "extra": "ignore", "frozen": True}

    name: str = Field(default="")
    kwargs: dict[str, Any] = Field(default_factory=dict)


class ModelConfigSchema(BaseModel):
    """Pure data structure for model-specific configuration.

    No aliases are provided - use canonical field names only.

    Strictness (H4): unlike :class:`OptimizationConfigSchema` (which is
    ``extra="forbid"``), the ``model`` block stays ``extra="ignore"`` *for now*.
    The block is intentionally polymorphic — each generator architecture takes
    a different set of constructor knobs, and the canonical home for those is
    the open ``model_kwargs`` dict, which ``ModelBuilder.build_generator``
    forwards to the generator ``__init__``. Several live configs still place
    architecture knobs (``channel_multipliers``, ``num_res_blocks``, ``dropout``,
    ``attention_levels``, VAE ``latent_dim``, ...) at the *top level* of the
    ``model`` block, where ``build_generator`` silently drops them (they are NOT
    forwarded). Flipping to ``extra="forbid"`` would reject ~30 ``inprogress``
    configs at load time, and merely *moving* those keys into ``model_kwargs``
    changes runtime behaviour (the generator would suddenly receive kwargs it
    may not accept). That conform-then-forbid migration is tracked as a
    dedicated, cluster-auditable pass in
    ``TODO/backlog_model_block_strictness_2026_05_28.md`` — do NOT flip this to
    ``forbid`` until that pass lands. Architecture knobs belong in
    ``model_kwargs``; do not add new top-level fields for them.
    """

    model_config = {
        "protected_namespaces": (),
        # H4: kept "ignore" deliberately — see class docstring. The forbid
        # migration is deferred to TODO/backlog_model_block_strictness_2026_05_28.md.
        "extra": "ignore",
        "frozen": True,
    }

    # The block is extra="ignore", so a removed key (removals.py) is refused here by name.
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("model"))  # type: ignore[arg-type]
    )

    in_channels: int = Field(default=1, gt=0)
    out_channels: int = Field(default=1, gt=0)
    base_channels: int = Field(default=64, gt=0, description="Base channel count")
    depth: int = Field(default=4, ge=1, description="Model depth (number of blocks)")
    spatial_dims: int = Field(default=2, description="Spatial dimensions (2 or 3)")
    model_type: str = Field(default="unet")
    output_activation: str | None = Field(default=None)
    target_domain: str | None = Field(
        default=None,
        description="Domain where model operates: 'kspace' for k-space models, 'image' for image-domain models",
    )
    model_domain: str | None = Field(
        default=None,
        description="Domain tag for the model ('image' / 'kspace' / "
        "'complex'). Widely used across experiment configs as a parallel to "
        "target_domain. Declared explicitly (rather than left to extra=ignore) "
        "so it receives typed validation instead of being passed through "
        "untyped.",
    )
    output_type: str | None = Field(
        default=None,
        description="Declared output representation of the model "
        "('image' / 'kspace' / 'complex' / 'magnitude'). Declared explicitly "
        "so it receives typed validation instead of being passed through "
        "untyped.",
    )
    model_kwargs: dict[str, Any] = Field(default_factory=dict)

    checkpoint_path: str | None = Field(
        default=None,
        description="Optional path to another model's checkpoint to warm-start "
        "(transfer-init / condition) THIS model from at build time. The "
        "sequential-campaign injection target (inject_as: model.checkpoint_path) "
        "— declared as a real field (not left to extra='ignore') so the injected "
        "value survives re-validation and is actually loaded by ModelBuilder. "
        "This is NOT the resume-training path (that is --resume / "
        "training.multi.stages.*.checkpoint_path): it loads weights only, not "
        "optimizer/scheduler state.",
    )
    allow_frozen_physics_override: bool = Field(
        default=False,
        description="Let this run train physics parameters (data-consistency layers) its "
        "warm-start parent froze. The default refuses the checkpoint write on any change; the "
        "override is per run, never inherited, and the changed names are stamped under "
        "lifecycle.unfreeze in the manifest.",
    )
    warm_start: WarmStartConfigSchema | None = Field(
        default=None,
        description="Stage-1 autoencoder and pretrained-backbone checkpoints ModelBuilder "
        "loads into the built generator (train path only).",
    )

    latent_dim: int | None = Field(
        default=None,
        gt=0,
        description="Latent width forwarded to a constructor that names latent_dim; None pushes nothing, "
        "so every constructor keeps its own default.",
    )
    kan_type: str = Field(default="BSpline")
    wavelet_type: str | None = Field(
        default=None,
        description="Wavelet type for WavKAN: mexican_hat, morlet, dog, meyer, etc.",
    )
    wav_version: str | None = Field(
        default=None,
        description="Implementation version for WavKAN: base, fast, fast_plus_one",
    )
    input_type: str = Field(default="image")
    trellis: TrellisConfigSchema = Field(default_factory=TrellisConfigSchema)
    conditioning: ConditioningConfig = Field(
        default_factory=ConditioningConfig,
        description="Adaptive conditioning: which condition sources (severity, "
        "diffusion time, acquisition, contrast, motion pose) the model adapts to.",
    )
    initialization: InitializationConfigSchema = Field(
        default_factory=InitializationConfigSchema,
        description="Weight initialisation applied to the generator after construction, "
        "before any checkpoint load. 'default' keeps every module's own initialisation.",
    )
    trellis_vae: TrellisVAEConfigSchema | None = Field(default=None)
    generator_component: ModelComponentSchema | None = Field(default=None)
    discriminator_component: ModelComponentSchema | None = Field(
        default=None,
    )
    encoder_component: ModelComponentSchema | None = Field(default=None)
    decoder_component: ModelComponentSchema | None = Field(default=None)
    architecture: str | EncoderDecoderDefinitionSchema | None = Field(
        default=None,
    )

    # ==================== PHASE 5 ARCHITECTURE ENHANCEMENTS ====================
    # Phase 5 parameters are now passed via model_kwargs:
    # - attention_type: 'dual_domain' enables PhaseSafeDualAttention
    # - phase_safe_attention_num_heads / _reduction: the two keys
    #   kspace_cold_diffusion_generator.py reads for that block. Width is controlled
    #   by _reduction (hidden_dim = in_channels * 2 // reduction); the attention is
    #   linear at native resolution, so there is no token cap to configure.
    # - reflect_padding_bottleneck_layers: Number of reflect-padded layers (default: 2)
    # See model_kwargs for details.
    #
    # `phase_safe_attention_hidden_dim` used to be listed here as "Hidden dimension
    # for attention (default: 128)". It was never read by anything: no key of that
    # name is looked up, and PhaseSafeDualAttention has no hidden-dim parameter to
    # receive it. The similarly-named `phase_safe_dim` belongs to CrossContrastOLMPA,
    # a different block reached only via attention_type: cross_contrast_olmpa.
    # Documenting a default for an unread key is what kept 58 arms declaring it.

    @field_validator("model_type")
    @classmethod
    def validate_model_type(cls, value: str) -> str:
        """Validate ``model_type`` against the live MODEL_REGISTRY (see the shared check)."""
        return _validate_model_type(value)

    @model_validator(mode="after")
    def _one_initialisation_owner(self) -> "ModelConfigSchema":
        if self.initialization.scheme != "default" and "weight_init" in self.model_kwargs:
            raise ValueError(
                "two owners of weight initialisation: model.model_kwargs.weight_init (read by "
                "the generator's constructor) and model.initialization.scheme; declare one"
            )
        return self

    @model_validator(mode="after")
    def _override_needs_a_parent(self) -> "ModelConfigSchema":
        if self.allow_frozen_physics_override and not self.checkpoint_path:
            raise ValueError("model.allow_frozen_physics_override needs model.checkpoint_path (the parent)")
        return self

    @model_validator(mode="after")
    def _no_legacy_held_out_grid(self) -> "ModelConfigSchema":
        twin = self.model_kwargs.get("digital_twin_kwargs")
        if isinstance(twin, dict) and "held_out_severity_grid" in twin:
            raise ValueError(
                "`model.model_kwargs.digital_twin_kwargs.held_out_severity_grid` was retired "
                "(2026-11-19): nothing reads it. Declare acceleration rungs at "
                "`validation.gates.held_out_accelerations` (diffusion) or severity multipliers "
                "at `validation.gates.held_out_severity_grid`, with held_out_severity_eval: true."
            )
        return self

    @field_validator("kan_type")
    @classmethod
    def validate_kan_type(cls, value: str) -> str:
        if value not in VALID_KAN_TYPES:
            raise ValueError(f"kan_type must be one of {VALID_KAN_TYPES}")
        return value

    @field_validator("input_type")
    @classmethod
    def validate_input_type(cls, value: str) -> str:
        if value not in VALID_INPUT_TYPES:
            raise ValueError(f"input_type must be one of {VALID_INPUT_TYPES}")
        return value

    @field_validator("trellis_vae", mode="after")
    @classmethod
    def ensure_trellis_vae_config(
        cls,
        value: TrellisVAEConfigSchema | None,
        info: ValidationInfo,
    ) -> TrellisVAEConfigSchema | None:
        data = getattr(info, "data", {}) or {}
        model_type = data.get("model_type")
        if (
            model_type
            and model_type
            in {
                "trellis_structured_vae",
                "trellis_gaussian_vae",
                "trellis_mesh_vae",
            }
            and value is None
        ):
            return TrellisVAEConfigSchema()
        return value
