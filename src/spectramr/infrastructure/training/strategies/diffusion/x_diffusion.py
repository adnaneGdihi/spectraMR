"""XDiffusionTrainingStrategy: the cross-modal conditioned diffusion strategy."""

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.distributed.owned_modules import OWNED_PARAM_GROUP
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.diffusion import (
    x_diffusion_conditioning,
    x_diffusion_objective,
)
from spectramr.infrastructure.training.strategies.diffusion.x_diffusion_step import XDiffusionStep
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedDiffusionLossComputer


class XDiffusionTrainingStrategy(XDiffusionStep, BaseTrainingStrategy):
    """X-Diffusion training strategy for cross-modal multi-contrast synthesis.

    Extends vanilla diffusion to handle multi-modal cross-contrast generation.
    Learns to synthesize diverse MRI contrast images from conditioned source modality
    (e.g., T1-weighted → T2-weighted, FLAIR, PD) via score-based diffusion.\n    ## Extension Over Standard Diffusion

    **Standard Diffusion**: Single modality, unconditional generation (x_0)
    **X-Diffusion**: Multi-contrast, conditional generation

    Input: T1-weighted or any source modality
    Output: Target contrasts (T2, FLAIR, PD, etc.) via diffusion conditioning

    ## Core Concepts

    **Cross-Modal Generation**:
    - Condition network on source modality features
    - Diffusion model generates diverse target contrasts
    - Accounts for contrast-specific physics (T1/T2 relaxation, field effects)

    **Multi-Contrast Architecture**:
    - **Condition Encoder**: Maps source contrast → embedding (T1 → z_cond)
    - **Diffusion UNet**: Conditioned on z_cond for all timesteps
    - **Output**: Target contrast generation (T2, FLAIR, PD, etc.)

    ## Training Process (as currently implemented)

    1. **Sample Timestep**: t ~ [1, T)
    2. **Sample Noise**: ε ~ N(0, I)
    3. **Forward Diffusion**: x_t = √ᾱ_t·x_target + √(1-ᾱ_t)·ε  (cosine ᾱ_t)
    4. **Model**: UNet(x_t, t) → x̂_0  (t passed only if forward accepts it)
    5. **Loss**: L(x̂_0, x_target)  (config losses; MSE fallback)
    6. **Backward**: gradient flows to the UNet

    .. note::
       Cross-modal **condition encoding** (a learned ``z_cond`` head on the
       source modality, step "Prepare Condition" / "UNet(x_t, t, z_cond)") is
       wired when the optional ``cross_modal`` block is present under
       ``training.diffusion`` (see Configuration). When that block is absent the
       strategy degrades to a single-modality denoiser (the source modality
       enters only as the diffusion ``x_0`` target) — and crucially does NOT
       advertise any cross-modal knob it has not read. When the block IS present,
       every advertised knob is read, validated (unknown ``condition_encoder``
       raises, per pitfall #9), the encoder's parameters are registered on the
       generator optimizer so they actually train, and the resolved values are
       stamped into ``self.cross_modal_provenance`` (pitfall #15).

    ## Configuration

    - `training.training_mode`: 'x_diffusion' or 'diffusion'
    - `training.diffusion.timesteps`: Diffusion steps (1000 typical) — READ
    - `training.diffusion.cross_modal`: optional dict enabling source-modality
      conditioning. Recognized keys (each read + validated + stamped):

      * ``enabled`` (bool): turn cross-modal conditioning on.
      * ``source_modality`` (str): label of the conditioning modality (stamped).
      * ``target_modalities`` (list[str]): target contrast labels (stamped).
      * ``condition_embedding_dim`` (int > 0): size of the ``z_cond`` code.
      * ``num_contrasts`` (int > 0): number of target modalities (stamped).
      * ``condition_encoder`` (str): encoder type; must be ``"conv"`` — any
        other value RAISES at construction (no silent fallback, pitfall #9).

      The condition embedding is fed to the generator's ``forward`` only if it
      accepts a ``cond`` / ``context`` / ``condition`` kwarg; if cross-modal is
      enabled but the generator accepts none of them, construction RAISES
      rather than silently dropping the condition (pitfall #9).

    ## 3D Generation Support

    **Volumetric Extension**:
    - Condition on 2D slice or 3D volume slices
    - Generate full 3D volume per modality
    - Can handle anisotropic (thick slice) data

    **Configuration**:
    - `training.diffusion.volumetric`: true for 3D
    - `training.diffusion.volume_depth`: Z-dimension (40-80 mm)
    - `training.diffusion.slice_thickness`: Acquisition thickness

    ## Loss Components

    1. **Diffusion Loss**: Score matching on target contrast
       - ||ε_θ(x_t, t, z_cond) - ε||²
       - Denoising objective per modality

    2. **Modality Consistency**: Matching modality-specific statistics
       - Histogram/intensity distribution match
       - Tissue-specific contrast ranges

    3. **Condition Matching**: Ensure condition is properly used
       - Optional: Discriminator on (condition, generated) pairs

    4. **Physics Constraints** (optional):
       - Tissue parameter bounds per modality
       - T1/T2 ratios across contrasts

    ## Key Features

    ✅ **Multi-Modal**: Generate any contrast from any conditioner
    ✅ **Flexible**: Works with 2D slices or 3D volumes
    ✅ **Robust**: Conditional score matching handles modality variation
    ✅ **Diverse**: Can generate multiple mode hypotheses via sampling variance
    ✅ **Physics-Aware**: Optional physics constraints per modality

    ## Inference

    1. **Input**: Source modality (T1-weighted volume)
    2. **Encode Condition**: z_cond = Encoder(T1)
    3. **Sample Noise**: x_T ~ N(0, I)
    4. **Reverse Diffusion**: x_{t-1} ~ p(x_{t-1}|x_t, z_cond)
       - For t = T, T-1, ..., 1, 0:
       - μ = (x_t - σ_t²·ε_θ(x_t, t, z_cond)) / √ᾱ_t
       - x_{t-1} = μ + σ_t·z
    5. **Output**: Generated target contrast (T2, FLAIR, PD)

    ## Multi-Contrast Synthesis

    **Sequential Generation**:
    - Generate T2 from T1
    - Generate FLAIR from T1
    - Generate PD from T1
    - Each uses same condition, independent noise → diverse outputs

    **Joint Generation**:
    - Condition on T1, generate T2 + FLAIR simultaneously
    - Shares condition features, reduces computation
    - Enforces anatomical consistency across contrasts

    ## Acquisition Scenarios

    1. **Provided T1 Only**: Generate missing contrasts (synthetic FLAIR, etc.)
    2. **Quality Improvement**: Denoise/super-res existing contrasts
    3. **Cross-Protocol**: Map from 3T protocol to 0.05T protocol
    4. **Time Series**: Generate 4D (x,y,z,t) dynamic contrasts

    Attributes:
        state: TrainingState with multi-contrast model
        loss_computer: UnifiedDiffusionLossComputer for cross-modal loss
        condition_encoder: Strategy-owned ``nn.Module`` mapping the source
            modality → conditioning embedding. ``None`` unless the
            ``training.diffusion.cross_modal`` block is enabled.
        cross_modal_provenance: dict of the resolved cross-modal knob values
            stamped at construction (empty when cross-modal is disabled).
        device: Computation device (CUDA/CPU)

    References:
        - Conditioned Score Matching: Extensions of score-based diffusion
        - Zhao et al. (2020): Synthesizing MRI Images with Diffusion Models
    """  # noqa: RUF002

    capabilities = StrategyCapabilities(
        paradigm="x_diffusion",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It needs the conditioning modality and a reverse sampler; no inference "
        "strategy supplies them."
    )

    # parallel_compat: The cross-modal condition encoder is declared separately (a bare group,
    # refused under ddp when cross_modal is on); otherwise the generator runs only through its
    # wrapped forward.
    parallel_compat = frozenset({"replicated"})

    #: Loss ownership (issue #1918). Unlike its sibling this class does not use a
    #: loss computer: ``_compute_losses_impl`` iterates ``self.env.losses`` directly
    #: and accumulates ``weight * loss_val`` with the weight read from the same
    #: loss-weight SSOT (``_get_loss_weight``). Every builder-produced entry --
    #: which is every declared ``losses.*_losses`` entry -- therefore reaches the
    #: objective, so the flag is True. Nothing is computed inline, and an empty
    #: ``env.losses`` raises rather than falling back to a default loss.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    reports_loss_terms: ClassVar[bool] = True

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)

        # Initialize strategy-specific components using unified loss computer
        self.loss_computer = UnifiedDiffusionLossComputer(
            config=self.config, device=self.device, losses=self.env.losses
        )

        # X-Diffusion supports AMP like other diffusion models
        # FP16 forward pass with FP32 schedule

        # No second setup call: ``BaseTrainingStrategy.__init__`` already ran the hook, and a
        # repeat builds a second condition encoder and leaves an orphan param group on opt_g.

    # Condition-encoder types the strategy knows how to build. An unknown value
    # in the YAML must RAISE (pitfall #9), never fall back to a default.
    _VALID_CONDITION_ENCODERS = ("conv",)

    # Generator forward kwargs that can carry the source-modality embedding,
    # in priority order. The first one the generator accepts is used.
    _CONDITION_FORWARD_KWARGS = ("cond", "context", "condition", "conditioning")

    _setup_strategy_specific_components = (
        x_diffusion_conditioning._setup_strategy_specific_components
    )

    _refuse_unread_schedule_knobs = x_diffusion_conditioning._refuse_unread_schedule_knobs

    _condition_embedding = x_diffusion_conditioning._condition_embedding

    _require_same_shape = staticmethod(x_diffusion_objective._require_same_shape)

    _validation_generator_forward = x_diffusion_objective._validation_generator_forward

    _resolve_cross_modal_config = x_diffusion_conditioning._resolve_cross_modal_config

    _cross_modal_block = staticmethod(x_diffusion_conditioning._cross_modal_block)

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        declared = super().owned_module_declarations(config)
        if cls._cross_modal_block(config) is not None:
            declared += (("condition_encoder", OWNED_PARAM_GROUP),)
        return declared

    _setup_cross_modal_conditioning = x_diffusion_conditioning._setup_cross_modal_conditioning

    _resolve_condition_forward_kwarg = x_diffusion_conditioning._resolve_condition_forward_kwarg

    _cosine_alpha_bar = staticmethod(x_diffusion_objective._cosine_alpha_bar)
