"""Multi-contrast, contrast and manifest-role blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.acquisition_params import (
    AcquisitionParamsSchema,
    ReferenceTissuePanelConfig,
)


class MultiContrastConfigSchema(BaseModel):
    """Pattern C — per-sample contrast-id conditioning (FiLM).

    Opt-in toggle for training a single model on a heterogeneous cohort
    (T1/T2/FLAIR/PD) where each sample carries a contrast label. When
    ``enabled=True`` the data pipeline emits a ``contrast_idx`` long tensor
    on every batch and the strategy passes it to ``model.forward(...,
    contrast_idx=...)``. The model is responsible for consuming it (typically
    via ``nn.Embedding(n_contrasts, ...)`` (width: a ``model_kwargs`` knob) feeding FiLM);
    the Tier-1 audit ``multi_contrast_model_support`` guards against silently
    selecting a model that ignores the id. It checks **both** consumers --
    ``model.model_type`` and, when one is declared,
    ``model.discriminator_component.name`` -- because an unconditioned critic
    drops ``contrast_idx`` just as silently as an unconditioned generator
    (#1931).

    Distinguish from:

    - ``input_contrast`` / ``target_contrast`` — Pattern A (cross-contrast
      *translation*, fixed source→target normalization). Independent of this
      block.
    - ``MultiContrastFusionGenerator`` — Pattern B (channel-stacked fusion
      where every sample contains *all* contrasts). Does not use ``contrast_idx``.
    """

    # extra="ignore" so v6.1 additive sub-fields don't break v6.0 YAMLs that
    # carry stray keys; explicit fields below still type-check at load time.
    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle for Pattern C contrast-id conditioning.",
    )
    n_contrasts: int = Field(
        default=4,
        ge=1,
        description=(
            "Cohort cardinality (e.g. 4 = T1/T2/FLAIR/PD). Must match the "
            "model's ``nn.Embedding(n_contrasts, ...)`` lookup table size."
        ),
    )
    contrast_map: dict[str, int] = Field(
        default_factory=lambda: {"T1": 0, "T2": 1, "FLAIR": 2, "PD": 3},
        description=(
            "Mapping from contrast name (case-insensitive substring of the "
            "filename) to integer id. Datasets like M4Raw use this to derive "
            "``contrast_idx`` automatically. Override to extend the cohort."
        ),
    )
    acquisition_params: list[AcquisitionParamsSchema] | None = Field(
        default=None,
        description=(
            "Optional per-contrast physical acquisition parameters "
            "(TE/TR/TI/FA/B0/contrast_type). When set, the strategy passes "
            "the per-sample (TE,TR,TI,FA,B0) into the model's "
            "AcquisitionEmbedding instead of (or in addition to) the bare "
            "contrast_idx — allowing harmonisation across vendors and field "
            "strengths and unlocking BlochConsistencyLoss for parameter-map "
            "bottlenecks. Indices must align with `contrast_map`. "
            "See docs/multi_contrast.md."
        ),
    )

    # === v6.1 — multi-contrast SSL extensions (Item 1 of multi-contrast remaining) ===
    positive_sampling: Literal["co_registered_subject", "same_volume_slice"] = Field(
        default="co_registered_subject",
        description=(
            "InfoNCE positive pair for multi-contrast SSL. ``co_registered_subject``: two "
            "different co-registered contrasts of the same slice (``m4raw_triplet`` with "
            "``contrastive_views``). ``same_volume_slice`` needs an augmentation pair that no "
            "producer emits yet, so it raises at dataset build."
        ),
    )
    negative_sampling: Literal["cross_subject", "cross_volume"] = Field(
        default="cross_subject",
        description=(
            "InfoNCE negatives. ``cross_subject``: in-batch samples of other subjects (the "
            "producer emits ``subject_index`` so same-subject pairs can be masked); "
            "``cross_volume``: every other in-batch sample."
        ),
    )

    # === v6.1 — vendor / protocol soft-prompt extensions (Item 4) ===
    vendor_map: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Optional mapping from vendor / protocol identifier to integer id, "
            "consumed by ``VendorPromptEmbedding``. Empty dict disables vendor "
            "conditioning (v6.0 semantics)."
        ),
    )
    n_vendors: int = Field(
        default=0,
        ge=0,
        description=(
            "Cohort cardinality for vendor/protocol soft-prompt embeddings. "
            "Must equal ``len(vendor_map)`` when both are set."
        ),
    )

    # === PMPS Phase-0 — Bloch-grounded acquisition encoding ===
    bloch_grounded: bool = Field(
        default=False,
        description=(
            "Switch contrast conditioning from a categorical lookup to a "
            "Bloch-signature embedding on a fixed reference-tissue panel. "
            "When ``True`` the strategy mounts the ``bloch_signal_encoder`` "
            "block (registered in models/blocks/bloch_signal_encoder.py) and "
            "passes the acquisition vector ``(TE, TR, TI, FA, B0)`` through it "
            "instead of (or in addition to) the bare contrast id. Audit "
            "check ``bloch_grounded_requires_reference_panel`` enforces the "
            "well-formedness of the panel when this is set."
        ),
    )
    reference_panel: ReferenceTissuePanelConfig | None = Field(
        default=None,
        description=(
            "Reference-tissue panel consumed by the BlochSignalEncoder. "
            "Required when ``bloch_grounded=True``."
        ),
    )

    @model_validator(mode="after")
    def _validate_bloch_grounded(self) -> "MultiContrastConfigSchema":
        """Reject Bloch-grounded conditioning without acquisition_params/panel.

        Re-using the existing ``acquisition_params`` field for the
        physical protocol means the Tier-1 audit can validate both
        Bloch-signature embeddings and parameter-map bottlenecks with a
        single sub-block. The audit equivalent of this check
        (``bloch_grounded_requires_reference_panel``,
        ``acquisition_params_required_for_bloch_grounded``) lives in
        ``infrastructure/validation/pmps_checks.py`` for actionable error
        messages at audit time; the schema-level guard catches the same
        cases at load time.
        """
        if self.bloch_grounded:
            if self.reference_panel is None:
                raise ValueError(
                    "multi_contrast.bloch_grounded=True requires "
                    "multi_contrast.reference_panel. Add at minimum "
                    "`reference_panel: {tissues: [gm, wm, csf]}`."
                )
            if not self.acquisition_params:
                raise ValueError(
                    "multi_contrast.bloch_grounded=True requires "
                    "multi_contrast.acquisition_params (non-empty). The "
                    "BlochSignalEncoder needs (TE, TR, TI, FA, B0) per "
                    "contrast to produce embeddings."
                )
        return self


class ContrastConfigSchema(BaseModel):
    """Configuration for MRI contrast-specific normalization.

    Used in contrast-aware paired datasets where input and target
    have different contrasts requiring separate normalization strategies.

    Example YAML:
        input_contrast:
          name: ULF_64mT
          normalization: percentile
          percentile: 99.5
          out_range: [0.0, 1.0]
          clamp: true
          keywords: ['64mt', 'ulf', 'lf']
    """

    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)

    name: str = Field(
        ..., description="Contrast identifier (e.g., 'T1w', 'T2w', 'ULF_64mT', 'HF_3T')"
    )
    normalization: Literal["percentile", "zscore", "minmax", "none"] = Field(
        default="percentile",
        description="Normalization strategy: 'percentile' (robust), 'zscore' (mean/std), 'minmax' (0-1), 'none'",
    )
    percentile: float = Field(
        default=99.5,
        ge=0.0,
        le=100.0,
        description="Upper percentile for robust normalization (0-100)",
    )
    out_range: tuple[float, float] = Field(
        default=(0.0, 1.0), description="Output range after normalization (min, max)"
    )
    clamp: bool = Field(default=True, description="Whether to clamp values to out_range")
    noise_gate: bool = Field(
        default=False,
        description="Enable ULF noise gating (hard-clip background noise)",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Keywords to match in filenames for contrast detection (e.g., ['64mt', 'ulf'])",
    )


class ManifestRoleConfigSchema(BaseModel):
    """Configuration for manifest role assignments in data loading.

    Defines which manifest pickles serve as inputs vs targets.
    Supports multiple inputs for SSL and multiple targets for multi-task learning.

    Example YAML:
        manifest_roles:
          inputs:
            - manifest: "fastmri_brain_multicoil_kspace.pkl"
              key: "kspace_input"
            - manifest: "fastmri_brain_multicoil_image_normalized.pkl"
              key: "image_auxiliary"  # SSL secondary input
          targets:
            - manifest: "fastmri_brain_multicoil_image_gt.pkl"
              key: "target"
          auxiliary:
            - manifest: "fastmri_brain_multicoil_coil_sensitivity.pkl"
              key: "sensitivity_maps"
    """

    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)

    # Input manifests (can be multiple for SSL)
    inputs: list[dict[str, str]] = Field(
        default_factory=lambda: [{"manifest": "", "key": "input"}],
        description="List of input manifests with keys. Each dict has 'manifest' (pkl path) and 'key' (tensor name)",
    )

    # Target manifests
    targets: list[dict[str, str]] = Field(
        default_factory=lambda: [{"manifest": "", "key": "target"}],
        description="List of target manifests with keys",
    )

    # Auxiliary data (coil sensitivity, etc.)
    auxiliary: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of auxiliary manifests (e.g., coil sensitivity maps)",
    )
