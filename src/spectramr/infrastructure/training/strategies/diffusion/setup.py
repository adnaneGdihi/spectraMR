"""Setup hooks of DiffusionTrainingStrategy."""

from spectramr.core.module_utils import unwrap_model
from spectramr.core.parameter_free import strategy_builds_no_optimizer
from spectramr.infrastructure.checkpointing.restore import ZeroOverlapError, weights
from spectramr.infrastructure.training.strategies.guide_gain_seam import (
    guide_declared_in,
)
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import (
    gain_declared_in,
    refuse_unscorable_gain,
)
from spectramr.infrastructure.training.strategies.mixins.adversarial import attach_critic_window
from spectramr.infrastructure.training.strategies.score_sde_engine import (
    ScoreSDEEngine,
    build_score_sde_engine,
)
from spectramr.infrastructure.training.t0_predc_probe import generator_exposes_pre_dc
from spectramr.infrastructure.training.utils.metric_windows import TimestepBinnedError


def _setup_strategy_specific_components(self) -> None:
    """Initialize diffusion-specific components and perform validation.

    ``BaseTrainingStrategy.__init__`` calls this hook before our ``__init__``
    body reaches :meth:`initialize_diffusion_parameters`, so on that first
    (premature) invocation the diffusion schedule does not exist yet and
    ``_bind_generator_reverse_schedule`` below died on ``self.num_timesteps``
    — how ``stage2_ldm_ulf_to_hf`` failed on 2026-07-25. The base justifies
    the early call with "all setup methods are idempotent", but the hazard is
    running *too early*, not twice. Defer to the explicit call at the end of
    ``__init__``, which runs once our invariants hold.
    """
    from spectramr.infrastructure.training.strategies.diffusion.strategy import (
        DiffusionTrainingStrategy,
    )

    if not getattr(self, "_diffusion_initialized", False):
        return
    self._verify_strategy_config()

    # OPTIMIZATION (Phase 3C): Cache frequently-accessed config values
    self._cached_log_interval = self.config.logging.intervals.log
    self._cached_normalize_kspace = self.config.data.processing.enable_kspace_normalization
    # One warning per run, not one per step: 30,000 copies would bury it.
    # Guards all three "the batch arrived unnormalized" states, not just the
    # identity-scale one it was named for (#1211).
    self._warned_batch_unnormalized = False
    # ✅ SSOT: Direct access to model.in_channels (schema default exists)
    self._cached_in_channels = self.config.model.in_channels
    # ✅ SSOT: Direct access to optimization config (trust schema defaults)
    self._cached_gradient_clip_enabled = self.config.optimization.gradient.clip.enabled
    self._cached_gradient_clip_value = self.config.optimization.gradient.clip.value

    # --- [NEW LOGGING] ---
    gen = self.generator_model
    model_name = type(gen).__name__
    param_count = sum(p.numel() for p in gen.parameters())
    trainable_count = sum(p.numel() for p in gen.parameters() if p.requires_grad)

    self.logging_service.log_info(f"🚀 Active Diffusion Model: {model_name}")
    self.logging_service.log_info(
        f"📊 Model Parameters: {param_count:,} total, {trainable_count:,} trainable"
    )

    if hasattr(gen, "in_channels"):
        self.logging_service.log_info(f"   Input Channels: {gen.in_channels}")
    # ---------------------

    self._bind_generator_reverse_schedule()
    self._bind_acquisition_table()
    self._score_sde = build_score_sde_engine(self)
    if self._score_sde is not None:
        self.logging_service.log_info(f"Score-SDE engine: {self._score_sde.describe()}")
    # Only this class's own loss path stamps the per-timestep error; an override,
    # the score-SDE early return or a strategy that never trains declares no column.
    self._timestep_window = None
    if (
        type(self)._compute_losses_impl is DiffusionTrainingStrategy._compute_losses_impl
        and self._score_sde is None
        and not strategy_builds_no_optimizer(type(self))
    ):
        self._timestep_window = TimestepBinnedError(self.num_timesteps, self.device)
        self._metric_windows = (self._timestep_window,)
    # The critic step (``train_step``) runs exactly when a discriminator is attached;
    # its computer scores the director's ``adversarial`` module, which sets the columns.
    self._critic_window = None
    if getattr(self.env, "discriminator", None) is not None and not strategy_builds_no_optimizer(
        type(self)
    ):
        self._critic_window = attach_critic_window(
            self, (getattr(self.env, "losses", None) or {}).get("adversarial")
        )
    gain_facts = {
        "exposes_pre_dc": generator_exposes_pre_dc(unwrap_model(gen)),
        "owns_validation": isinstance(self._score_sde, ScoreSDEEngine)
        and self._score_sde.owns_validation,
        "own_validation_path": type(self)._generate_validation_prediction
        is not DiffusionTrainingStrategy._generate_validation_prediction,
    }
    refuse_unscorable_gain(declared=gain_declared_in(self.config), **gain_facts)
    refuse_unscorable_gain(
        declared=guide_declared_in(self.config), names="ring_guide_*", **gain_facts
    )

    self._log_config_features(self.logging_service)

    # Mask generator and data consistency for k-space cold diffusion. The
    # schedule length is no longer passed: the generator comes off the
    # model's ``kspace_process``, which was built from the same
    # ``training.diffusion.timesteps`` (#2056).
    self.setup_kspace_components()

    # Initialize prior model if configured
    self._setup_prior_model()

    # Initialize validation step counter for image logging
    self.validation_step_count = 0
    self._validation_events = 0

    # ✅ Signal to train.py that this strategy handles its own image logging.
    # Without this flag, train.py's fallback path runs generator(input, timesteps=0)
    # and saves images via a DIFFERENT reconstruction operator, overwriting the
    # strategy's correctly processed images (ifft_magnitude + RSS).
    self.logs_validation_images_in_step = True

    # ===== LOG CONFIGURED LOSSES AT STARTUP =====
    # Read the loss-weight SSOT, not ``enable_*``/``lambda_*`` pairs (#1918, #1919).
    # The 11-entry list that stood here mirrored ONE schema block by hand, so it
    # printed nothing for the 58 kspace_filling arms that declare their objective in
    # ``losses.image_losses`` / ``losses.kspace_losses`` — the banner claimed no
    # losses while seven trained. The formatter always emits a line, including for a
    # genuinely empty arm: absent is a state to report, never to infer (NN18).
    self._log_loss_objective("[DiffusionStrategy]")


def _setup_prior_model(self) -> None:
    """Initialize prior model for conditioning if enabled."""
    if not hasattr(self.config, "data") or not hasattr(self.config.data, "prior_loading"):
        return

    prior_config = self.config.data.prior_loading
    if not prior_config.enabled:
        return

    self.logging_service.log_info(f"🔄 Loading prior model: {prior_config.source}")

    try:
        from spectramr.infrastructure.builders.leaf.model_builders import (
            GeneratorBuilder,
        )

        # ✅ SSOT: Direct access to model channels via leaf builder
        gen_builder = (
            GeneratorBuilder(self.config, self.device)
            .with_architecture(prior_config.source)
            .with_input_channels(self.config.model.in_channels)
            .with_output_channels(self.config.model.out_channels)
        )
        self.prior_model = gen_builder.validate().build()

        if prior_config.checkpoint_path:
            self.logging_service.log_info(
                f"   Loading weights from: {prior_config.checkpoint_path}"
            )
            try:
                report = weights(
                    prior_config.checkpoint_path,
                    "generator",
                    self.prior_model,
                    policy="overlap",
                )
            except FileNotFoundError as exc:
                # A declared prior that is not on disk must not degrade to random
                # weights while the arm still publishes as prior-conditioned (NN3).
                raise FileNotFoundError(
                    f"Prior checkpoint not found: {prior_config.checkpoint_path}. "
                    "`data.prior_loading.enabled: true` with a "
                    "`checkpoint_path` is a declaration that the prior IS "
                    "trained; running it with random weights would mislabel "
                    "the result. Fix the path, or set "
                    "`data.prior_loading.enabled: false`."
                ) from exc
            except ZeroOverlapError as exc:
                raise RuntimeError(
                    f"Prior checkpoint {prior_config.checkpoint_path} shares "
                    f"NO parameter names with the '{prior_config.source}' "
                    f"prior ({exc.expected} expected keys, "
                    f"{exc.unexpected} unexpected in the checkpoint). "
                    "The prior would be random weights. Point "
                    "`data.prior_loading.checkpoint_path` at a checkpoint of "
                    "this architecture, or disable `prior_loading`."
                ) from exc
            self.logging_service.log_info(
                f"   Matched {report.matched}/{report.total} prior parameters"
            )

        self.prior_model.eval()
        for param in self.prior_model.parameters():
            param.requires_grad = False

        self.logging_service.log_info("✅ Prior model loaded and frozen")

    except (FileNotFoundError, RuntimeError, KeyError) as e:
        self.logging_service.log_error(f"❌ Failed to load prior model: {e}")
        raise RuntimeError(
            f"Prior model initialization failed: {e}. Check checkpoint path and model architecture."
        ) from e
    except Exception as e:
        # Handle generic exception like ModelCreationError if imports missing
        self.logging_service.log_error(f"❌ Failed to load prior model: {e}")
        raise
