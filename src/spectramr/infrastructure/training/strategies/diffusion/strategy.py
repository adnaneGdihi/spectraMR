"""DiffusionXDiffusion Training Strategy Module

This module contains Diffusion and XDiffusion training strategies.
"""

# Config leak prevention: accelerator_kwargs now passed from config
# instead of hardcoded pattern overrides. See test_diffusion_leak.py for validation.

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.coil_sensitivity import (
    clear_smaps_spectrum_memo,
)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.diffusion import adversarial_step as _adv
from spectramr.infrastructure.training.strategies.diffusion import cascade_stamps as _stamps
from spectramr.infrastructure.training.strategies.diffusion import class_facts as _class_facts
from spectramr.infrastructure.training.strategies.diffusion import coil_maps as _coil
from spectramr.infrastructure.training.strategies.diffusion import critic as _critic
from spectramr.infrastructure.training.strategies.diffusion import critic_alignment as _calign
from spectramr.infrastructure.training.strategies.diffusion import debug_info as _dbg
from spectramr.infrastructure.training.strategies.diffusion import ensemble as _ensemble
from spectramr.infrastructure.training.strategies.diffusion import facts as _facts
from spectramr.infrastructure.training.strategies.diffusion import generator_call as _gcall
from spectramr.infrastructure.training.strategies.diffusion import infer_route as _infer_route
from spectramr.infrastructure.training.strategies.diffusion import initialise as _init
from spectramr.infrastructure.training.strategies.diffusion import input_dependence as _idep
from spectramr.infrastructure.training.strategies.diffusion import measurement_metrics as _mm
from spectramr.infrastructure.training.strategies.diffusion import output_fix as _ofix
from spectramr.infrastructure.training.strategies.diffusion import prediction_scale
from spectramr.infrastructure.training.strategies.diffusion import prediction_type as _ptype
from spectramr.infrastructure.training.strategies.diffusion import residual_calibration as _residual
from spectramr.infrastructure.training.strategies.diffusion import residual_scoring as _rscoring
from spectramr.infrastructure.training.strategies.diffusion import reverse_trajectory as _rtraj
from spectramr.infrastructure.training.strategies.diffusion import schedule_binding as _sched
from spectramr.infrastructure.training.strategies.diffusion import setup as _setup
from spectramr.infrastructure.training.strategies.diffusion import snapshots as _snaps
from spectramr.infrastructure.training.strategies.diffusion import t0_probe as _t0
from spectramr.infrastructure.training.strategies.diffusion import timesteps as _tsteps
from spectramr.infrastructure.training.strategies.diffusion import training_metrics as _tmetrics
from spectramr.infrastructure.training.strategies.diffusion import validation_sampling as _vsamp
from spectramr.infrastructure.training.strategies.diffusion.inputs_pass import (
    DiffusionInputPreparer,
)
from spectramr.infrastructure.training.strategies.diffusion.losses_pass import (
    DiffusionLossAssembler,
)
from spectramr.infrastructure.training.strategies.diffusion.metrics_pass import (
    DiffusionValidationMetrics,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_pass import (
    DiffusionValidationPredictor,
)
from spectramr.infrastructure.training.strategies.diffusion.tb_images import TensorBoardImageLogger
from spectramr.infrastructure.training.strategies.diffusion.twin import (
    _cold_twin_blocker,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _MEASUREMENT_AWARE_METRIC_NAMES,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_pass import (
    DiffusionValidationStep,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import (
    MeasuredMapStash,
)
from spectramr.infrastructure.training.strategies.mixins.adversarial import (
    AdversarialMixin,
)
from spectramr.infrastructure.training.strategies.mixins.kspace import declared_rep_fusion
from spectramr.infrastructure.training.strategies.residual_calibration_pass import (
    CalibrationRung,
    ResidualCalibrationPass,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualEnsembleSeam,
    ResidualRung,
)
from spectramr.infrastructure.training.strategies.score_sde_config import declared_sde
from spectramr.infrastructure.training.strategies.score_sde_engine import (
    ScoreSDEEngine,
)
from spectramr.infrastructure.training.strategies.score_sde_rung_scored import RungScoredEngine
from spectramr.infrastructure.training.utils.diffusion_mixin import (
    DiffusionStrategyMixin,
)
from spectramr.infrastructure.training.utils.metric_windows import (
    CriticDiagnosticsWindow,
    TimestepBinnedError,
)
from spectramr.models.losses.build_set import r1_request_sources

logger = logging.getLogger(__name__)


def _owns_cold_validation(cls: type) -> bool:
    """Whether ``cls`` validates through ``DiffusionTrainingStrategy.validation_step``."""
    owner = next(k for k in cls.__mro__ if "validation_step" in k.__dict__)
    return owner is DiffusionTrainingStrategy


class DiffusionTrainingStrategy(BaseTrainingStrategy, DiffusionStrategyMixin, AdversarialMixin):
    """Diffusion training strategy with shared diffusion behavior.

    Implements score-based diffusion models for image reconstruction. Supports both
    forward and reverse process training with configurable noise schedules (linear,
    cosine, etc.).

    ## Training Process

    1. **Forward Process**: Gradually add Gaussian noise to clean images
    2. **Reverse Process**: Train network to predict noise at each timestep
    3. **Loss Computation**: MSE/L1 loss between predicted and actual noise
    4. **Validation**: Generate samples via reverse process (DDIM, DDPM)

    ## Key Configuration Parameters

    - `training.training_mode`: Must be 'diffusion'
    - `training.diffusion.timesteps`: Number of diffusion steps (e.g., 1000)
    - `training.diffusion.noise_schedule`: Schedule type ('linear', 'cosine')
    - `model.model_type`: Generator architecture (e.g., 'standard_unet')

    ## Cross-Domain Support

    Handles both image and k-space domains via FFT transformations:
    - Detects input domain (image vs. k-space complex)
    - Auto-transforms to model domain via `_prepare_model_input()`
    - Supports cold diffusion (deterministic degradation)

    ## Loss Components

    Computes multiple loss terms via `UnifiedDiffusionLossComputer`:
    - **Diffusion Loss**: Denoising objective (primary)
    - **Adversarial Loss**: Optional GAN-style discriminator loss
    - **Perceptual Loss**: Optional VGG/LPIPS consistency
    - **Reconstruction Loss**: L1/L2 with target

    Attributes:
        state: TrainingState containing model, config, device
        loss_computer: UnifiedDiffusionLossComputer for loss aggregation
        num_timesteps: Number of diffusion steps
        beta_schedule: Noise schedule type
        device: Torch device for computation
    """

    #: Undeclared ``training:`` keys this class reads; the audit reports any other. Not inherited.
    read_training_extras: ClassVar[frozenset[str]] = frozenset()

    validation_skips_input_preparation = "validation conditions on the loaded measurement through _prepare_validation_data, which applies the chains and k-space scaling but not the gate's model-domain conversion"

    reports_loss_terms: ClassVar[bool] = True
    kspace_line_saliency_forward: ClassVar[str] = "sampler"
    #: The cold k-space branch reads ``_line_saliency_perturb`` after building its rung.
    kspace_line_saliency_sampler_seam: ClassVar[bool] = True
    #: The cold rung's DC measurement is the loaded input masked at the rung, so a
    #: validation twin that corrupts that input corrupts the measurement too.
    dc_measures_loaded_input: ClassVar[bool] = True
    held_out_restores: ClassVar[tuple[str, ...]] = _class_facts.HELD_OUT_RESTORES

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass with its own validation step does not inherit the cold twin seam.
        if not _owns_cold_validation(cls):
            for name in ("dc_measures_loaded_input", "held_out_restores"):
                if name not in cls.__dict__:
                    setattr(cls, name, getattr(BaseTrainingStrategy, name))

    def finalize_validation(self) -> dict[str, float]:
        """Close the pass and release the per-batch map memos, so no validation tensor outlives it."""
        for name in ("_input_maps_memo", "_conditioning_maps_memo"):
            memo = vars(self).get(name)
            if memo is not None:
                memo.clear()
        clear_smaps_spectrum_memo()
        return super().finalize_validation()

    @classmethod
    def held_out_level_blocker(cls, config: object, kind: HeldOutLevelKind) -> str | None:
        if kind is HeldOutLevelKind.SEVERITY:
            return (
                f"{cls.__name__} scores held-out rungs as accelerations; declare them at "
                "validation.gates.held_out_accelerations, not as a severity grid"
            )
        if _owns_cold_validation(cls):
            if kind is HeldOutLevelKind.ACCELERATION:
                return None
            if kind is HeldOutLevelKind.VALIDATION_TWIN:
                return _cold_twin_blocker(cls, config)
        return super().held_out_level_blocker(config, kind)

    @classmethod
    def hallucination_test_blocker(cls, config: Any) -> str | None:
        if not _owns_cold_validation(cls):
            return super().hallucination_test_blocker(config)
        if not cls.validation_emits_rung_keys_only(config):
            return "it runs after the acceleration cascade, and the arm declares no undersampling"
        if declared_sde(config)[0] is not None:
            return "the score-SDE engine owns this arm's validation and does not compute it"
        return None

    validation_emits_rung_keys_only = classmethod(_facts.validation_emits_rung_keys_only)

    resolve_inference_family = classmethod(_facts.resolve_inference_family)
    standalone_infer_blocker = classmethod(_infer_route.standalone_infer_blocker)

    #: train_step calls super().train_step on every path, so the declared chains are applied.
    applies_pre_loss_target: ClassVar[bool] = True
    applies_pre_model: ClassVar[bool] = True
    delegates_to_base_train_step: ClassVar[bool] = True

    # parallel_compat: Runs under DDP / ZeRO 0-2 in production (about 250 arms). It unwraps via
    # .module and calls generator.sample, so FSDP / ZeRO-3 would read shards.
    parallel_compat = frozenset({"replicated"})

    #: The discriminator step adds the penalty through ``UnifiedGANLossComputer``.
    applies_r1: ClassVar[bool] = True

    #: The same step takes its critic loss from that computer.
    reads_critic_loss_knobs: ClassVar[bool] = True

    capabilities = _class_facts.DIFFUSION_CAPABILITIES

    #: Cold / Gaussian schedules build their own masks (``generate_batch_masks``).
    applies_undersampling = True
    #: The cold branch grades the zero-filled baseline from the MASKED measurement
    #: it built itself (``_zf_measurement``); the generic input-as-prediction
    #: baseline in ``ModelValidationMixin`` must not emit a second ``val_zf_*``.
    _owns_zero_filled_baseline = True
    #: Fingerprint of the masked input and mask the current rung scored, read and
    #: cleared by the cascade row (``core.validation_fingerprint``).
    _rung_input_fingerprint: torch.Tensor | None = None

    #: Loss ownership (issue #1918). Every ``losses.image_losses`` / ``kspace_losses``
    #: / ``complex_losses`` entry is built by ``LossBuilder`` into ``env.losses``,
    #: forwarded as ``losses_dict`` to ``UnifiedDiffusionLossComputer.compute`` (below,
    #: in ``_compute_losses_impl``), folded into ``components`` by that computer's
    #: dynamic-component loop, and weighted exactly once in ``_stack_components`` off
    #: the loss-weight SSOT. ``inline_losses`` names only the two structural terms the
    #: computer stacks with no list entry: ``diffusion`` (the denoising objective) and
    #: ``reconstruction`` (the fallback slot, which stands down when the same term
    #: arrives via ``losses_dict``). No corpus arm lists either name.
    #:
    #: Observed end-to-end on ``experiment_11_attention_none`` (2026-09-07), real
    #: builder output through the real computer: all 6 declared entries land in
    #: ``components``, finite, and ``sum(w * c) == total`` exactly --
    #: ``hfen`` (an image loss under ``output_domain: kspace``) arrives as a
    #: ``_BridgedLoss`` and contributes at its declared 0.3.
    inline_losses: ClassVar[frozenset[str]] = frozenset({"diffusion", "reconstruction"})
    folds_image_losses: ClassVar[bool] = True
    forwards_loss_components: ClassVar[bool] = True
    #: Every built entry goes to the loss computer as ``losses_dict``, whatever its list.
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset(
        {"image_losses", "kspace_losses", "complex_losses", "latent_losses"}
    )

    _apply_builder_image_losses = _sched._apply_builder_image_losses

    _generator_accepts_time = staticmethod(_sched._generator_accepts_time)

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        _init.initialise(self)

    _setup_strategy_specific_components = _setup._setup_strategy_specific_components

    _estimate_smaps_from_acs = _coil._estimate_smaps_from_acs

    _smaps_from_measured_input = _coil._smaps_from_measured_input

    _kspace_log_scaled_for_maps = _coil._kspace_log_scaled_for_maps

    _setup_prior_model = _setup._setup_prior_model

    #: True when the pixel path trains epsilon (declared training.diffusion.prediction_type).
    _pixel_epsilon: bool = False
    #: VE-SDE engine, set when the generator declares ``sde_type`` or carries a score prior; it
    #: owns the loss, and validation when ``owns_validation``. The hooks test ``isinstance`` so
    #: a MagicMock strategy in unit tests keeps the old path.
    _score_sde: ScoreSDEEngine | RungScoredEngine | None = None
    _timestep_window: TimestepBinnedError | None = None
    _critic_window: CriticDiagnosticsWindow | None = None

    applies_data_consistency_itself = _ptype.applies_data_consistency_itself

    _declared_prediction_type = _ptype._declared_prediction_type

    _validate_prediction_type = _ptype._validate_prediction_type

    _sample_pixel_epsilon = _ptype._sample_pixel_epsilon

    _bind_generator_reverse_schedule = _sched._bind_generator_reverse_schedule

    _bind_acquisition_table = _sched._bind_acquisition_table

    _is_latent_diffusion = _ptype._is_latent_diffusion

    _cold_degradation_source = _ptype._cold_degradation_source

    _min_meaningful_timestep = _ptype._min_meaningful_timestep

    _resolve_curriculum_once = _tsteps._resolve_curriculum_once

    _curriculum_timestep_cap = _tsteps._curriculum_timestep_cap

    def sample_timesteps(self, batch_size: int, iteration: int = 0) -> torch.Tensor:
        """Sample random timesteps respecting curriculum cap and sampling strategy.

        [STABILIZATION FIX 3.3] Enforces the iteration-based curriculum cap.
        [STABILIZATION FIX 4.0] Supports weighted timestep sampling strategies
        to prevent 2x acceleration regression during multi-scale training.

        Strategies:
            - 'uniform': Equal probability across [1, T_max] (default, backward-compatible).
            - 'importance': Quadratic bias P(t) ∝ (T_max - t)^2 toward smaller timesteps.
              Makes low timesteps ~4x more likely, preserving easy-case performance.
            - 'balanced_high_t': P(t) ∝ (1-eps)·t/Σt + eps/N — tilts toward the HARD
              high-acceleration regime (experiment_11 negative transfer) while a
              uniform floor keeps low t (R2x) from being starved.

        Args:
            batch_size: Number of timesteps to sample.
            iteration: Current training iteration (for curriculum cap).

        Returns:
            Tensor of sampled timesteps, shape (batch_size,).
        """
        return _tsteps.sample_timesteps(
            self,
            batch_size,
            iteration,
            parent=lambda: super(DiffusionTrainingStrategy, self).sample_timesteps(batch_size),
        )

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward diffusion process (diffuse data).

        Corrupts the input `x_start` at timestep `t` using noise or degradation mask.
        Supports both Gaussian diffusion (additive noise) and Cold Diffusion (masking).

        Args:
            x_start: Clean input data (B, C, H, W).
            t: Timesteps (B,).
            noise: Optional noise tensor. If None, generated based on schedule.

        Returns:
            Corrupted data at timestep t.
        """
        return _tsteps.q_sample(
            self,
            x_start,
            t,
            noise,
            parent=lambda: super(DiffusionTrainingStrategy, self).q_sample(x_start, t, noise),
        )

    _adversarial_loss_computer = _critic._adversarial_loss_computer

    _fake_for_critic = _critic._fake_for_critic

    _align_for_critic = staticmethod(_calign._align_for_critic)

    _critic_component_name = staticmethod(_calign._critic_component_name)

    _critic_accepts_complex = staticmethod(_calign._critic_accepts_complex)

    _critic_for_domain = _calign._critic_for_domain

    _critic_conditioning = _critic._critic_conditioning

    _wire_critic_smaps = _critic._wire_critic_smaps

    def _refuse_unapplied_r1(self) -> None:
        """Refuse an R1 request the discriminator step of this arm would not apply."""
        super()._refuse_unapplied_r1()
        config = self.env.config if self.env else self.config
        losses = config.losses
        if not isinstance(losses, LossConfigSchema):
            return
        sources = r1_request_sources(losses)
        if not sources:
            return
        problem = None
        if getattr(self.env, "discriminator", None) is None:
            problem = "the arm builds no discriminator"
        elif sources != ["losses.gan.lambda_r1"]:
            problem = "only losses.gan.enable_r1 / lambda_r1 reach the discriminator step"
        elif losses.gan.r1_interval <= 0:
            problem = "losses.gan.r1_interval is 0 and r1_probability is not read on this path"
        elif (
            (parallel := config.parallel) is not None
            and parallel.strategy == "deepspeed"
            and parallel.deepspeed.zero_stage >= 1
        ):
            # Recorded 2026-09-16 on the WGAN-GP penalty, the same double backward.
            problem = (
                "its double backward is not reducible under DeepSpeed ZeRO stage "
                f"{parallel.deepspeed.zero_stage} (reduce_ipg_grads raised IndexError); use "
                "zero_stage 0 or a replicated backend"
            )
        if problem:
            raise ConfigurationError(
                f"{type(self).__name__} cannot apply the R1 regularisation requested at "
                f"{', '.join(sources)}: {problem}."
            )

    def _build_adapter_chains(self) -> None:
        """Refuse a declared input chain on a repetition-fused arm at construction.

        Validation never runs ``rep_fusion``: the 5-D repetition axis is folded into the batch
        first. Training runs it inside the generator, so validation would not grade the function
        training fit. The chain itself is applied in the same order on both sides.
        """
        super()._build_adapter_chains()
        declared = [h for h in ("pre_model", "pre_loss_target") if self.adapter_chains.get(h)]
        if declared and declared_rep_fusion(self) is not None:
            raise ValueError(
                f"{type(self).__name__} declares adapters.{'/'.join(declared)} on a generator with "
                "repetition fusion (num_repetitions). Validation never runs rep_fusion (the 5-D "
                "repetition axis is folded first) while training runs it inside the generator, so "
                "validation would not grade what training fit. Remove the adapter or the repetitions."
            )
        if declared and getattr(self.env, "discriminator", None) is not None:
            raise ValueError(
                f"{type(self).__name__} declares adapters.{'/'.join(declared)} with an adversarial "
                "discriminator: the adversarial train_step does not apply the chains, so validation "
                "would not grade what training fit. Remove the adapter or the discriminator."
            )

    _refuse_untrained_operators = _critic._refuse_untrained_operators

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generator step, preceded by N discriminator steps when one is configured.

        ADDITIVE. With no discriminator this returns exactly what
        ``BaseTrainingStrategy.train_step`` returns, so every existing diffusion
        arm is bit-for-bit unchanged -- that is what makes the adversarial term
        an opt-in extra rather than a change of paradigm.

        Before this, a discriminator attached to a diffusion arm was BUILT and
        CONSULTED (the class docstring advertises "Adversarial Loss: Optional
        GAN-style discriminator loss", and ``_compute_losses_impl`` passes
        ``discriminator=`` to the loss computer) but never UPDATED: the class did
        not inherit ``AdversarialMixin``, defined no discriminator step, and had
        no ``train_step`` of its own. The critic stayed at its initialisation and
        fed the generator a meaningless signal -- the pitfall-#16 facade shape.
        """
        if not vars(self).get("_selection_operators_checked", False):
            self._refuse_untrained_operators()
            self._selection_operators_checked = True
        discriminator = getattr(self.env, "discriminator", None)
        if discriminator is None:
            return super().train_step(
                batch, epoch, input_batch=input_batch, target_batch=target_batch, **kwargs
            )

        # A discriminator without ``losses.gan`` cannot be trained: there is no
        # declared cadence and no declared adversarial weight.
        # ``_resolve_disc_updates`` raises with that message rather than
        # defaulting to 1, because inventing either would be the silent
        # substitution non-negotiables 3 and 8 forbid.
        return _adv.adversarial_step_configs(
            self,
            discriminator,
            batch,
            epoch,
            input_batch,
            target_batch,
            kwargs,
            base_step=lambda: super(DiffusionTrainingStrategy, self).train_step(
                batch, epoch, input_batch=input_batch, target_batch=target_batch, **kwargs
            ),
        )

    _sample_measurement_for_loss = _gcall._sample_measurement_for_loss

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses for the diffusion training step (refactored orchestrator).

        Refactored to delegate to focused helper methods:
        - _prepare_model_input: Setup model input (normalization, timesteps, forward process)
        - _build_generator_kwargs: Prepare generator kwargs
        - _forward_through_model: Forward pass through generator
        - _extract_and_fix_output: Post-process output to valid shape
        - _compute_and_log_debug_info: Debug logging and anomaly detection
        - loss_computer: Unified loss computation

        Args:
            input_batch: The input tensor (e.g., undersampled k-space).
            target_batch: The target tensor (e.g., fully-sampled k-space).
            epoch: Current epoch index.
            **kwargs: Additional context, including `batch_data` for metadata.

        Returns:
            A dictionary of loss tensors, including `g_total_loss` and individual components.
        """
        return DiffusionLossAssembler(self).run(input_batch, target_batch, epoch, **kwargs)

    _contrast_idx_from_batch = staticmethod(_coil._contrast_idx_from_batch)

    _measurement_noise_sigma = _gcall._measurement_noise_sigma

    _build_generator_kwargs = _gcall._build_generator_kwargs

    _forward_through_model = _gcall._forward_through_model

    _extract_and_fix_output = _ofix._extract_and_fix_output

    _training_metric_inputs = _tmetrics._training_metric_inputs

    _training_metric_smaps = _coil._training_metric_smaps

    _decode_latent_metric_pair = _tmetrics._decode_latent_metric_pair

    _record_timestep_error = _tmetrics._record_timestep_error

    declared_metric_keys = _tmetrics.declared_metric_keys

    _pre_dc_built = _tmetrics._pre_dc_built

    _pre_dc_fidelity_terms = _tmetrics._pre_dc_fidelity_terms

    _build_output_snapshot = _snaps._build_output_snapshot

    _snapshot_realised_acceleration = _snaps._snapshot_realised_acceleration

    _emit_cascade_val_snapshot = _snaps._emit_cascade_val_snapshot

    _model_input_channel_segments = _snaps._model_input_channel_segments

    _curriculum_r_max = staticmethod(_tsteps._curriculum_r_max)

    _compute_and_log_debug_info = _dbg._compute_and_log_debug_info

    _conditions_on_input = _gcall._conditions_on_input

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        """The condition is concatenated onto the noised target after the channel guard runs."""
        return (
            super().builds_own_model_input_for(config)
            or config.training.diffusion.condition_on_input is True
        )

    _maybe_condition_on_input = _gcall._maybe_condition_on_input

    def _prepare_diffusion_inputs(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_size: int,
        current_step: int,
        epoch: int,
        batch_data: Any,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Prepare model input: normalization, timesteps, and forward process.

        Handles:
        - Normalization (physics-compliant)
        - Timestep sampling/loading
        - Forward process (q_sample) to corrupt data
        - Model input concatenation for conditional models

        Args:
            input_batch: Undersampled/noisy input.
            target_batch: Ground truth signal.
            batch_size: Batch size.
            current_step: Current training step.
            epoch: Current epoch.
            batch_data: Metadata dictionary.

        Returns:
            Tuple of:
            - input_batch (possibly normalized)
            - target_batch (possibly normalized)
            - model_input (processed input to model)
            - noisy_images (from forward process)
            - timesteps (tensor)
            - is_cold_diffusion (bool)
            - is_latent_diffusion (bool)
            - mask (optional, for cold diffusion)
            - scale (optional, for normalization)
        """
        return DiffusionInputPreparer(self).run(
            input_batch, target_batch, batch_size, current_step, epoch, batch_data
        )

    _validation_loss = _idep._validation_loss

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Perform a single validation step for Diffusion models.

        Validates the model by generating predictions from undersampled/noisy inputs
        and comparing them to ground truth.

        Key features:
        -   **Deterministic Masking:** Uses pre-computed masks from the dataloader to prevent leakage.
        -   **Physics-Compliant Metrics:** Computes metrics in physical units (no arbitrary scaling).
        -   **TensorBoard Logging:** Logs sample images (predictions, targets, error maps).

        Args:
            input_batch: The undersampled/noisy validation input.
            target_batch: The ground truth to grade against.
            batch_data: The batch these tensors were lifted out of, forwarded by
                ``select_validation_extra_fields`` on the strength of this
                declaration. Needed to read the loader's published
                ``kspace_scale`` so the compensator does not re-normalize an
                already-normalized batch. ``None`` when a caller does not supply
                it; every downstream read tolerates that.
            **kwargs: Additional context (``batch_idx`` for logging control).

        Returns:
            A dictionary of validation metrics (e.g., ``val_psnr``, ``val_ssim``).
        """
        return DiffusionValidationStep(self).run(input_batch, target_batch, batch_data, **kwargs)

    _stamp_accel_psnr_gap = staticmethod(_stamps._stamp_accel_psnr_gap)

    _configured_validation_metrics = _stamps._configured_validation_metrics

    _stamp_accel_mean = staticmethod(_stamps._stamp_accel_mean)

    _stamp_zf_normalised_mean = staticmethod(_stamps._stamp_zf_normalised_mean)

    _apply_input_dependence_gate = _idep._apply_input_dependence_gate

    _cascade_prediction_image = _idep._cascade_prediction_image

    _apply_masking_and_verify = _vsamp._apply_masking_and_verify

    _cascade_levels_declared = _facts._cascade_levels_declared

    kspace_export_blocker = _facts.kspace_export_blocker

    _held_out_acceleration_points = _facts._held_out_acceleration_points

    _posterior_sampler_declared = _facts._posterior_sampler_declared
    _validates_through_pixel_chain = _facts._validates_through_pixel_chain

    _resolve_validation_sampling_steps = _vsamp._resolve_validation_sampling_steps

    sampler_sweep_facts = _vsamp.sampler_sweep_facts

    _consistency_validation_steps = _vsamp._consistency_validation_steps

    _sample_multistep_chunked = _vsamp._sample_multistep_chunked

    _reverse_trajectory_metrics = _rtraj._reverse_trajectory_metrics

    _resolve_validation_ensemble = _ensemble._resolve_validation_ensemble

    _resolve_residual_ensemble = _residual._resolve_residual_ensemble

    bind_residual_checkpoint = _residual.bind_residual_checkpoint

    _residual_accelerations = _residual._residual_accelerations

    _draw_residual_members = _residual._draw_residual_members

    _residual_key = _residual._residual_key

    _calibration_support = _residual._calibration_support

    finish_residual_calibration = _residual.finish_residual_calibration

    _scoring_noise_covariance = _rscoring._scoring_noise_covariance

    _scoring_noise_factor = _rscoring._scoring_noise_factor

    _residual_references = _rscoring._residual_references

    _sample_ensemble_chunked = _ensemble._sample_ensemble_chunked

    _ensemble_std_in_metric_domain = _ensemble._ensemble_std_in_metric_domain

    _ensemble_metrics = _ensemble._ensemble_metrics

    _validation_events: int

    def on_validation_start(self) -> None:
        super().on_validation_start()
        self._validation_events += 1

    def note_skipped_validation(self) -> None:
        super().note_skipped_validation()
        self._validation_events += 1

    _maybe_hallucination_metrics = _ensemble._maybe_hallucination_metrics

    def _generate_validation_prediction(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        *,
        start_timestep: int | None = None,
        with_second_repetition: bool = False,
        accel: float | None = None,
    ) -> torch.Tensor | None:
        """Generate model predictions for validation (refactored orchestrator).

        ``accel`` is the rung's acceleration, read only by a Stage A residual draw.

        ``with_second_repetition`` (the scored rungs only) also runs the cold branch on
        ``heldout_a`` at the same rung and mask when a ``ring_input_noise_gain_*`` name is
        declared, and stashes that output beside the rung mask for the scoring seam.

        The cold branch builds the rung's mask and measurement through
        ``_cold_rung_input_and_mask``.

        ``start_timestep`` is the timestep the input is actually degraded at, and
        it is the HEAD of the cold reverse trajectory. Keyword-only and defaulting
        to ``None`` so the six non-cascading call sites keep the legacy
        fully-degraded head; cascading validation passes the rung's own ``t_used``.
        Taken as a Python ``int`` rather than read off the ``timestep`` tensor
        precisely so it costs no GPU sync inside the validation loop
        (non-negotiable 9).
        """
        return DiffusionValidationPredictor(self).run(
            input_batch,
            target_batch,
            timestep,
            batch_data,
            kwargs,
            start_timestep=start_timestep,
            with_second_repetition=with_second_repetition,
            accel=accel,
        )

    def _compute_validation_metrics(
        self,
        hr_fakes: torch.Tensor,
        target_batch: torch.Tensor,
        input_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        scale_factor: torch.Tensor,
        batch_idx: int = 0,
        cascade_level: float | None = None,
        heldout: bool = False,
        timestep_used: int | None = None,
        acceleration_realized: float | None = None,
        emit_reports: bool = True,
        pre_dc_probe: bool = False,
    ) -> dict[str, float]:
        """Compute validation metrics.

        Args:
            cascade_level: Acceleration factor for the current cascade pass
                (e.g., 2.0, 8.0, 32.0). Threaded through to the validation
                image saver so each level lands in its own PNG instead of
                overwriting earlier levels — the May 2026
                "experiment_11 fake images doubled" symptom was the 32x
                level overwriting the 4x / 8x renders, leaving only the
                worst-case heavily-aliased output on disk. ``None`` falls
                back to the legacy single-prefix behaviour.
            heldout: True for a point from the opt-in held-out severity grid
                rather than the in-distribution ladder. Recorded as a per-case
                COLUMN, not as a naming convention — the flat metrics spell it
                ``_heldout_<R>x``, which means a reader who filters on
                acceleration alone silently pools out-of-distribution points
                with in-distribution ones.
            timestep_used: The scalar timestep this rung actually ran at,
                already resolved by the caller. Passed in rather than reduced
                from ``timestep`` here so the per-case row costs no GPU sync
                (non-negotiable 9); ``None`` leaves the column blank, which is
                the honest reading of "not resolved" — 0 is a real timestep.
            acceleration_realized: What the schedule decoded ``timestep_used``
                back to, as already computed by the caller for the tall row
                (#1295) -- passed in rather than re-inverted here so the two
                surfaces cannot disagree. ``None`` on the linear-fallback path,
                where there is no schedule to invert, and left blank rather than
                restated as the request.
            emit_reports: False suppresses the TensorBoard/report-recorder
                emission while still returning the numbers. Needed because this
                method is called a SECOND time on the same batch by the t=0
                pre-DC probe (#1682) to score a different prediction; the
                emission is not idempotent -- it appends a per-case row through
                ``feed_report_case_recorder`` and, at ``cascade_level=None``,
                takes the legacy single-prefix path that overwrites the
                per-level PNGs. Scoring is side-effect free; emitting is not.
            pre_dc_probe: True when ``hr_fakes`` is the t=0 pre-DC proposal. Its
                scale relation is still stamped as metrics, but it does not raise
                the ``[Validation Scale]`` warning meant for the reported output.
        """
        return DiffusionValidationMetrics(self).run(
            hr_fakes,
            target_batch,
            input_batch,
            timestep,
            batch_data,
            scale_factor,
            batch_idx,
            cascade_level,
            heldout,
            timestep_used,
            acceleration_realized,
            emit_reports,
            pre_dc_probe,
        )

    _cold_rung_input_and_mask = _t0._cold_rung_input_and_mask

    _t0_pre_dc_probe_metrics = _t0._t0_pre_dc_probe_metrics

    _PRED_SCALE_WARN_FRACTION: float = _class_facts._PRED_SCALE_WARN_FRACTION

    _ZF_BASELINE_METRICS: tuple[str, ...] = _class_facts._ZF_BASELINE_METRICS

    #: The k-space the model was actually handed, stashed by
    #: ``_generate_validation_prediction`` and popped by
    #: ``_compute_validation_metrics``. Declared on the CLASS (rather than
    #: reached through ``getattr(self, ..., None)``) so "no measurement
    #: recorded" is a declared state and not an absent-attribute fallback.
    _zf_measurement: torch.Tensor | None = None

    #: The rung's sampling mask, stashed beside ``_zf_measurement`` by
    #: ``_generate_validation_prediction``. The measurement-aware metrics used to
    #: infer it as ``(measured.abs() > 0)``, which is wrong on this corpus: M4Raw
    #: stores a 195-of-256 readout window, so ~24.5% of every "measurement" is a
    #: structural zero that the inferred support counts as an unacquired line.
    #: ``eta_null`` and ``fabrication_excess`` then read the readout window as
    #: invented content. Declared on the CLASS for the same reason as
    #: ``_zf_measurement``: absent is a state, not a missing attribute.
    _rung_mask: torch.Tensor | None = None

    #: The beyond-the-cap rung set last warned about, so the warning fires once
    #: per change of the set rather than once per validation batch.
    _beyond_cap_warned: tuple[int, ...] | None = None

    #: ``[B, 1, H, W]`` plane of the lines the scanner wrote, stashed and cleared
    #: beside the mask it qualifies (``_rung_acquired`` for validation,
    #: ``_acquired_plane`` for the training step). ``None`` = no declared line
    #: axis, which keeps the null-band terms' legacy weights.
    _rung_acquired: torch.Tensor | None = None
    _acquired_plane: torch.Tensor | None = None

    #: The rung's measurement-only coil maps (``validation.scoring.measurement_maps``),
    #: stashed and cleared beside ``_rung_mask``. ``None`` = the family was not
    #: declared, or the rung was not a cold-branch prediction (the t=0 probe).
    _rung_measured_maps: MeasuredMapStash | None = None

    #: The pre-DC proposals on the input and on ``heldout_a`` at the rung's mask
    #: (``ring_input_noise_gain_*``), stashed and cleared beside ``_rung_mask``. ``None`` = no
    #: gain name is declared, or the prediction was not a scored rung (the t=0 probe).
    _rung_gain_proposals: tuple[torch.Tensor, torch.Tensor] | None = None
    #: The pre-DC proposals under the guide and the placebo guide (``ring_guide_gain_*``).
    _rung_guide_proposals: tuple[torch.Tensor, torch.Tensor] | None = None

    _written_support_of = staticmethod(_coil._written_support_of)

    _acquired_plane_of = _coil._acquired_plane_of

    _ENSEMBLE_METRICS: tuple[str, ...] = _class_facts._ENSEMBLE_METRICS

    #: The N reverse samples (k-space, model units, ``[N, B, C, H, W]``) that
    #: ``_generate_validation_prediction`` draws when
    #: ``validation.sampling.ensemble_samples > 1``, popped by
    #: ``_compute_validation_metrics``. Class-declared for the same reason as
    #: ``_zf_measurement``: "no ensemble" is a declared state, and a stack can
    #: never outlive its rung.
    _ensemble_members: torch.Tensor | None = None

    #: One batch's Stage A residual draw, stashed and popped like ``_ensemble_members``;
    #: the seam that drew it (loaded once per pass) and the checkpoint it is keyed by.
    _residual_rung: ResidualRung | None = None
    _residual_seam: ResidualEnsembleSeam | None = None
    residual_checkpoint: str | None = None
    #: The calibration pass's per-rung support (popped like the draw) and its accumulator.
    _calibration_rung: CalibrationRung | None = None
    _calibration_pass: ResidualCalibrationPass | None = None

    #: The resolved ensemble knobs, stamped once by
    #: ``_resolve_validation_ensemble`` (non-negotiable 8): the declared N and k
    #: beside the sigma and seed the sampler actually runs with.
    ensemble_provenance: dict[str, Any] | None = None

    #: The reasons absent ``val_rev_s*`` columns were already explained, one log line each.
    step_telemetry_omissions_logged: frozenset[tuple[Any, ...]] = frozenset()

    routes_context_metric = classmethod(_mm.routes_context_metric)

    _MEASUREMENT_AWARE_METRICS: tuple[str, ...] = _MEASUREMENT_AWARE_METRIC_NAMES

    _T0_PROBE_KEPT_METRICS: tuple[str, ...] = _class_facts._T0_PROBE_KEPT_METRICS

    _t0_probe_dropped_metrics = classmethod(_t0._t0_probe_dropped_metrics)

    _K_SPACE_METRICS: tuple[str, ...] = _class_facts._K_SPACE_METRICS

    _measurement_aware_metrics = _mm._measurement_aware_metrics

    _process_degrades_off_grid = _mm._process_degrades_off_grid

    _measure_prediction_scale = staticmethod(prediction_scale._measure_prediction_scale)

    _resolve_federated_target_start = staticmethod(prediction_scale._resolve_federated_target_start)

    _validation_image_step = prediction_scale._validation_image_step

    def _log_validation_images_to_tensorboard(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        inputs: torch.Tensor | None,
        metrics: dict,
        batch_idx: int = 0,
        is_image_domain: bool = False,
        inputs_are_image: bool = False,
        cascade_level: float | None = None,
        federated_target_channel_start: "torch.Tensor | int | None" = None,
        context: "Mapping[str, Any] | None" = None,
    ) -> None:
        """Log validation predictions and targets to TensorBoard as images.

        Args:
            cascade_level: Acceleration factor for this validation pass.
                Encoded into the saved-image prefix so multiple cascade
                levels (e.g. 2x / 8x / 32x) land in distinct files instead
                of overwriting one another. ``None`` preserves the legacy
                "validation_*.png" naming.
        """
        return TensorBoardImageLogger(self).log(
            predictions,
            targets,
            inputs,
            metrics,
            batch_idx,
            is_image_domain,
            inputs_are_image,
            cascade_level,
            federated_target_channel_start,
            context,
        )

    get_noise_prediction = _sched.get_noise_prediction
