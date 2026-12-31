"""Base Training Strategies Module

This module contains the base training strategies and foundational classes,
including TrainingStepStrategy and BaseTrainingStrategy implementing the Template Method pattern.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.nn as nn

# Type checking imports (avoid circular dependencies)
if TYPE_CHECKING:
    from spectramr.domain.interfaces.service_interfaces import ILoggingService


from spectramr.core import snapshot_trace
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    PostModelContext,
    apply_pre_loss_target,
    apply_pre_model,
)

# Phase 2: Use frozen TrainingEnvironment from builders (SSOT)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.metrics.metrics_reporter import MetricsReporter
from spectramr.infrastructure.training.mixed_precision import (
    MixedPrecisionConfig,
    MixedPrecisionIntegrationHelper,
    needs_cross_rank_inf_flag,
    resolve_amp_precision,
)
from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
from spectramr.infrastructure.training.parameter_penalty import ParameterPenaltyHook
from spectramr.infrastructure.training.strategies.base_support import (
    adapter_chains as _adapter_chains,
)
from spectramr.infrastructure.training.strategies.base_support import (
    capabilities as _capabilities,
)
from spectramr.infrastructure.training.strategies.base_support import (
    gradient_clipping as _gradient_clipping,
)
from spectramr.infrastructure.training.strategies.base_support import (
    input_contract as _input_contract,
)
from spectramr.infrastructure.training.strategies.base_support import (
    loss_orchestration as _loss_orchestration,
)
from spectramr.infrastructure.training.strategies.base_support import (
    loss_weights as _loss_weights,
)
from spectramr.infrastructure.training.strategies.base_support import (
    owned_state as _owned_state,
)
from spectramr.infrastructure.training.strategies.base_support import (
    refusals as _refusals,
)
from spectramr.infrastructure.training.strategies.base_support import (
    snapshots as _snapshots,
)
from spectramr.infrastructure.training.strategies.base_support import (
    step_metrics as _step_metrics,
)
from spectramr.infrastructure.training.strategies.base_support.results import (  # noqa: F401
    HANDLED_TRAINING_ERRORS,
    PAST_WARMUP,
    LossResult,
)
from spectramr.infrastructure.training.strategies.base_support.training_step_strategy import (
    TrainingStepStrategy,
)
from spectramr.infrastructure.training.strategies.mixins.batch_preparation import (
    BatchPreparationMixin,
)
from spectramr.infrastructure.training.strategies.mixins.conditioning_mixin import (
    ConditioningMixin,
)
from spectramr.infrastructure.training.strategies.mixins.ema import EMAMixin
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.strategies.mixins.utils import (  # noqa: F401  # noqa: F401
    _CALLABLE_KWARG_CACHE,
    _callable_accepts_kwarg,
    _get_config_value,
    interleave_complex_channels,
    pick_present,
    reduce_on_device,
)
from spectramr.infrastructure.training.strategies.mixins.validation import ValidationMixin
from spectramr.infrastructure.training.utils.transform_ops import ComplexTensorHandler
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.weights import (
    LossWeightTable,
)

logger = logging.getLogger(__name__)


# Mixins

logger = logging.getLogger(__name__)


#: Strategy classes whose ``validation_feeds_loaded_input`` was derived, not declared.
_DERIVED_FEED_FLAGS: set[type] = set()


def _feeds_loaded_input(cls: type) -> bool:
    """True when the nearest ``validation_step`` owner is a generic validation mixin.

    A class that declares ``validation_feeds_loaded_input`` itself decides for its subclasses
    until one of them owns ``validation_step`` again.
    """
    from spectramr.infrastructure.training.strategies.mixins.model_validation import (
        ModelValidationMixin,
    )

    for klass in cls.__mro__:
        if "validation_feeds_loaded_input" in klass.__dict__ and klass not in _DERIVED_FEED_FLAGS:
            return bool(klass.__dict__["validation_feeds_loaded_input"])
        if "validation_step" in klass.__dict__:
            return klass in (MetricsMixin, ModelValidationMixin)
    return False


class BaseTrainingStrategy(
    KspaceMixin,
    EMAMixin,
    ConditioningMixin,
    TrainingStepStrategy,
    MetricsMixin,
    BatchPreparationMixin,
    ValidationMixin,
):
    """Base training strategy implementing the Template Method pattern.

    This class orchestrates the complete training workflow for MRI reconstruction
    models. It provides:
    - Automatic Mixed Precision (AMP) integration
    - Gradient clipping and anomaly detection
    - K-space operations and physics-based constraints
    - Exponential Moving Average (EMA) for model weights
    - Configurable optimizer stepping strategies

    The Template Method pattern is realized by `train_step()`, which orchestrates
    the fixed execution flow below. (Note: `train_step()` is NOT yet decorated
    `@final` — that enforcement is pending the `@accepts_step_io` signature
    migration tracked in ``tests/architecture/baselines/step_signature_drift.txt``;
    subclasses currently override it.) The flow:
    1. Batch preparation and device transfer
    2. Model forward pass with AMP
    3. Loss computation (strategy-specific via `_compute_losses_impl`)
    4. Backward pass with gradient clipping
    5. Optimizer stepping with anomaly detection

    Attributes:
        config: Immutable Pydantic configuration (Single Source of Truth).
        logging_service: Structured logging interface.
        amp_policy: Automatic Mixed Precision configuration.
        amp_helper: Helper for AMP context management.
        metrics_reporter: Metrics aggregation and logging.
        trainer: Unified orchestrator for executing optimization closures.
        fft: FFT/IFFT operations for k-space transforms.
        mask_generator: K-space undersampling mask generation.
        complex_handler: Complex-valued tensor utilities.
        _global_step: Training step counter.

    Raises:
        ValueError: If configuration is missing required sections.
        AttributeError: If generator model cannot be resolved from state.

    Example:
        >>> from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionTrainingStrategy
        >>> strategy = ReconstructionTrainingStrategy(env=training_env)
        >>> losses_record = trainer.execute_step(strategy.train_step(batch, epoch=0, step=100))
    """

    #: Declarative capability contract: the imaging-regime × task tags
    #: (``workflows`` / ``tasks``), the ``paradigm``, and the dotted
    #: ``required_config_fields`` that must resolve to non-None at audit time.
    #: The default is the empty contract — "unannotated, skip the check"
    #: (mirrors the ``ModelCapabilities`` all-None convention); a strategy opts
    #: in by overriding this ClassVar. Read by the maturity ledger
    #: (``workflows``, via ``workflow_ledger.strategies_tagged``) and by
    #: :meth:`TrainingStrategyFactory.get_strategy_capabilities` (config
    #: fields). See :mod:`spectramr.models.capabilities`.
    #:
    #: DECLARE THIS EXACTLY ONCE. Two workstreams each added a copy of this
    #: ClassVar and the second silently shadowed the first — harmless only
    #: because both defaults were equal. Pinned by an ast-level test, since a
    #: duplicate declaration has no runtime signature to assert against.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities()

    #: ``{term: knob}`` for a warm-up the strategy applies itself on top of the weight table's
    #: gate (a linear ramp or phase switch the gate cannot express). The B4 warm-up harness
    #: reads it so no ramp is invisible; every other warm-up belongs to the weight table.
    inline_warmup_ramps: ClassVar[dict[str, str]] = {}

    #: True when the strategy builds its OWN undersampling masks from the
    #: ``undersampling:`` block (cold-diffusion schedules, the k-space mixin's
    #: batch masks, the VF digital twin). The audit's
    #: ``undersampling_block_is_applied`` witness reads it: an arm whose block
    #: reaches neither the loader (``data.trajectory`` /
    #: ``data.image_undersampling``) nor a strategy that says so here is
    #: advertising an acceleration that nothing applies (cohort review
    #: 2026-09-02, T0.6: 106 image-domain arms).
    applies_undersampling: ClassVar[bool] = False

    #: Canonical image-loss names this strategy computes INSIDE its own
    #: ``_compute_losses_impl`` (``l1`` for an inline fidelity term; a registered
    #: name such as ``cocycle_consistency`` when the strategy owns that term).
    #: ``None`` = ownership not declared: the audit's
    #: ``image_losses_reach_the_objective`` witness reports such a strategy as
    #: UNVERIFIED and errors only on declared ones, and ``LossBuilder.validate()``
    #: refuses its empty loss stack -- silence is not a claim of ownership. Declared
    #: here alongside ``folds_image_losses = False``, an empty stack is the design
    #: instead and the build proceeds (``loss_folding.declares_inline_objective``,
    #: the one owner of that pairing). The fold
    #: (``loss_folding_apply.fold_builder_image_losses``) skips exactly this set, so a
    #: declared inline term is never counted twice (mrixfields review 2026-09-03).
    inline_losses: ClassVar[frozenset[str] | None] = None

    #: The losses this strategy trains on, ``name -> loss list``. An arm that declares one of
    #: them nowhere is refused by the audit and ``LossBuilder`` (``required_losses.py``).
    required_losses: ClassVar[Mapping[str, str]] = MappingProxyType({})

    #: Loss names whose list-entry ``kwargs:`` this strategy builds through
    #: ``build_listed_losses``/``resolve_entry_kwargs``. A name in ``inline_losses`` and not
    #: here is refused by ``LossBuilder`` when its entry carries kwargs, since the inline
    #: term would ignore them (``inline_entry_kwargs``).
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset()

    #: True when every other ``losses.image_losses`` entry reaches the objective.
    #: There are FIVE routes, all enumerated in ``test_loss_ownership.ROUTE_MARKERS``
    #: (the one owner of that vocabulary): the parent's builder path
    #: (``super()._compute_losses_impl``), the strategy's own
    #: ``_apply_builder_image_losses`` call, the shared ``fold_builder_image_losses``
    #: helper, forwarding ``env.losses`` as ``losses_dict`` to a unified loss
    #: computer, and iterating ``env_losses.items()`` to accumulate
    #: ``weight * loss``. A strategy that overrides ``_compute_losses_impl`` with
    #: none of them declares False, and the witness then rejects any declared entry
    #: outside ``inline_losses`` as a decoy.
    #:
    #: The fourth route is a HAND-OFF, not a fold: it only reaches the objective if
    #: the receiving computer reads the dict; ``test_loss_ownership.DROPPING_COMPUTERS``
    #: names any computer that accepts ``losses_dict`` and discards it.
    #:
    #: ``test_loss_ownership`` pins a True value against the source for every one of
    #: the 153 strategy classes. The pin is ONE-DIRECTIONAL by design: declaring
    #: False costs you nothing but honesty -- the witness then reports every
    #: non-inline declared entry through ``unreachable_image_losses`` -- while
    #: declaring True buys a silent PASS. Only the silent direction is gated, which
    #: also lets a strategy whose fold is FILTERED (``SSDUReconstructionStrategy``
    #: runs only names containing ``ssdu``) declare False truthfully even though it
    #: matches a route marker textually.
    folds_image_losses: ClassVar[bool | None] = None

    #: The loss lists (``loss_folding.LOSS_LISTS``) whose built ``env.losses`` entries
    #: this strategy adds to its objective. ``None`` = undeclared: the
    #: ``domain_losses_reach_the_objective`` witness reports k-space, complex and latent
    #: entries as UNVERIFIED. When declared it must agree with ``folds_image_losses``
    #: about ``image_losses`` (``loss_folding.declared_folded_loss_lists`` raises).
    folded_loss_lists: ClassVar[frozenset[str] | None] = None

    #: True when an EMPTY ``LossBuilder`` stack is this strategy's design even though it folds
    #: image losses: the objective is computed inline and a declared image term, if any, is
    #: folded on top. ``loss_folding.declares_inline_objective`` reads it; it is set only on
    #: strategies that compute their whole objective themselves.
    empty_loss_stack_is_design: ClassVar[bool] = False

    #: On-device diagnostic windows (``utils/metric_windows.py``) drained once per logged
    #: step by ``drain_window_metrics``; their columns are declared by ``declared_metric_keys``.
    _metric_windows: tuple[Any, ...] = ()

    #: Which parallel backends this strategy declares it can run under -- a subset
    #: of ``{"replicated", "sharded"}`` (see
    #: :mod:`spectramr.infrastructure.distributed.strategy_compat`). ``None`` is
    #: undeclared. Restrictions are inherited, permissions are not, so a subclass
    #: redeclares rather than inheriting a parent's audit.
    parallel_compat: ClassVar[frozenset[str] | None] = None

    #: True only on the class whose ``train_step`` computes the R1 penalty the config requests;
    #: a subclass that overrides ``train_step`` redeclares it, and every other strategy
    #: refuses the request at construction.
    applies_r1: ClassVar[bool] = False

    #: True only on the class whose ``train_step`` builds its critic loss through
    #: ``UnifiedGANLossComputer``, the reader of ``losses.gan.scale_critic_loss_by_lambda_adv``
    #: and ``r1_lazy_scaling``; every other strategy refuses a non-default value.
    reads_critic_loss_knobs: ClassVar[bool] = False

    logging_service: ILoggingService

    #: Set True by strategies whose generator emits MORE output channels than the
    #: target by design — distributional / parametric heads (heteroscedastic
    #: ``[mean, logvar]``, evidential, variational priors) where the strategy
    #: self-computes the likelihood from the extra channels. The strict
    #: out_channels-vs-target width guard in :meth:`train_step` would otherwise
    #: reject these (e.g. the mrixfields ``b29_heteroscedastic_ulf`` crash:
    #: "Model outputs 2 channels, but target dataset provided 1"). The Open-Closed
    #: replacement for the hard-coded ``evidential_unet`` model-type escape.
    predicts_distribution_params: ClassVar[bool] = False

    #: True when the target holds the acquired series the strategy RENDERS from the
    #: model's output (e.g. tissue maps rendered into T1w/T2w/FLAIR), so its width is
    #: the number of series, not ``out_channels``. The width guard then defers; the
    #: input guard still applies, unlike ``synthesises_model_input``.
    renders_target_series: ClassVar[bool] = False

    #: True when the strategy synthesises the generator's input itself instead of
    #: passing ``input_batch`` through (the virtual-fiducial family real-stacks a
    #: digital-twin-corrupted complex image; multi-coil EI applies ``A^H``). The
    #: channel guard in :meth:`train_step` is then skipped, since it would compare
    #: a tensor the model never consumes. Read through
    #: :meth:`builds_own_model_input`, which a strategy overrides when the answer
    #: depends on its configuration.
    synthesises_model_input: ClassVar[bool] = False
    #: The step forms ``A^H y`` from the batch, so a k-space loader feeds an image-domain network.
    feeds_measurement_adjoint: ClassVar[bool] = False
    #: ``validation_step`` hands the batch, and so its coil maps, to the metric transform.
    passes_batch_to_metric_transform: ClassVar[bool] = False

    #: True when the step dict carries ``self.loss_computer``'s
    #: ``LossOutput.components`` verbatim. The CSV header resolver
    #: (``training_loop.resolve_producer_declared_columns``) then declares the
    #: computer's ``stamped_component_keys``, which no config traversal can name
    #: (e.g. ``loss_nonfinite_substitutions``, #2546).
    forwards_loss_components: ClassVar[bool] = False

    #: False on a strategy whose training step never calls ``_compute_training_metrics``
    #: (or ``_score_training_views``); the CSV header then omits ``train_*`` columns
    #: rather than promise columns that stay empty (#183).
    reports_train_metrics: ClassVar[bool] = True

    #: False on a strategy whose validation scores in its own ``validation_step`` and never
    #: calls the metric-transform dispatcher; the audit then refuses a declared
    #: ``validation.scoring.output_transform``, which would be inert (non-negotiable 8).
    scores_output_transform: ClassVar[bool] = True

    #: True when every weighted term of the closure's loss reaches the armed loss-term
    #: sinks (``_stack_components`` or ``report_weighted_terms``). Inherited; a subclass
    #: that adds an unreported term sets it False (the sum check raises otherwise).
    reports_loss_terms: ClassVar[bool] = False

    #: How the validation forward reconstructs from (k-space, mask), for the line saliency
    #: diagnostic: ``single`` (one deterministic call on the loaded measurement),
    #: ``sampler`` (a multi-step sampler) or ``undeclared`` (refused).
    kspace_line_saliency_forward: ClassVar[str] = "undeclared"
    #: Under ``sampler``: whether the rung seam the diagnostic perturbs is wired.
    kspace_line_saliency_sampler_seam: ClassVar[bool] = False

    #: Names of the ``torch.Generator`` attributes that drive training-step
    #: randomness (a k-space split, a group or operator draw). The base
    #: ``strategy_state_dict`` carries them through the checkpoint, so a resume
    #: continues each stream; build them with ``rng_streams.rank_seeded_generator``
    #: so data-parallel ranks draw differently. Declared rather than discovered:
    #: a stream reseeded on every call, or built lazily after a checkpoint, must
    #: not be saved.
    checkpointed_streams: ClassVar[tuple[str, ...]] = ()
    #: Integer schedule counters (e.g. a step count that anneals a knob) carried through
    #: the checkpoint, so a resume continues the schedule instead of restarting it.
    checkpointed_counters: ClassVar[tuple[str, ...]] = ()
    #: Attributes ``_compute_losses_impl`` advances (seams, queues, acquired lines) that the
    #: ``val_loss`` re-run must leave as it found them; each class names only its own.
    validation_restored_state: ClassVar[tuple[str, ...]] = ()
    #: True when the objective differentiates with respect to an input (PGD perturbation,
    #: PINN coordinates), so the ``val_loss`` re-run must run with autograd enabled.
    objective_needs_input_grad: ClassVar[bool] = False

    #: True when a train_step override applies the declared ``pre_loss_target`` chain itself.
    applies_pre_loss_target: ClassVar[bool] = False

    #: True on a class whose loss reads ``batch["target"]``, which no adapter chain reaches.
    reads_raw_batch_target: ClassVar[bool] = False

    #: True on a class whose ``train_step`` override applies a declared ``pre_model`` chain.
    applies_pre_model: ClassVar[bool] = False

    #: True on a class whose ``train_step`` override calls ``super().train_step`` on every path.
    delegates_to_base_train_step: ClassVar[bool] = False

    #: False on a class whose training generator call is not the one the default validation
    #: step makes: a different input or signature, so applying the chains there is not enough.
    default_validation_mirrors_training: ClassVar[bool] = True

    applies_declared_target_chain = _capabilities.applies_declared_target_chain
    applies_declared_input_chain = _capabilities.applies_declared_input_chain
    validation_emits_rung_keys_only = classmethod(_capabilities.validation_emits_rung_keys_only)
    converts_loader_target = classmethod(_capabilities.converts_loader_target)
    validation_applies_declared_chains = _capabilities.validation_applies_declared_chains

    #: True on a class whose own definitions of the methods in
    #: ``_POST_MODEL_METHODS`` apply the declared ``post_model`` chain.
    applies_post_model: ClassVar[bool] = False

    #: The methods the generator output passes through: the training forward, the
    #: training loss step and the validation step. Each must be defined by a class
    #: that declares ``applies_post_model``.
    _POST_MODEL_METHODS: ClassVar[tuple[str, ...]] = (
        "_generate_predictions",
        "_compute_losses_impl",
        "validation_step",
    )

    applies_declared_post_model = _capabilities.applies_declared_post_model
    builds_own_model_input = _capabilities.builds_own_model_input
    builds_own_model_input_for = classmethod(_capabilities.builds_own_model_input_for)
    reaches_base_width_guard = classmethod(_capabilities.reaches_base_width_guard)
    target_width_guard_deferral = classmethod(_capabilities.target_width_guard_deferral)

    #: Takes no optimisation step (certify-only over a frozen checkpoint): ``epochs: 0`` is its contract.
    trains_nothing: ClassVar[bool] = False

    #: Inference strategy that serves this strategy's checkpoints; ``None`` makes ``infer`` refuse.
    inference_family: ClassVar[str | None] = None
    #: What the validation forward needs that ``infer --input`` cannot supply; named on refusal.
    inference_requires: ClassVar[str | None] = None

    resolve_inference_family = classmethod(_capabilities.resolve_inference_family)
    resolve_paradigm = classmethod(_capabilities.resolve_paradigm)
    resolve_inference_requirement = classmethod(_capabilities.resolve_inference_requirement)
    standalone_infer_blocker = classmethod(_capabilities.standalone_infer_blocker)

    #: Whether ``validation_step`` scores the loaded input; derived in ``__init_subclass__``
    #: from the ``validation_step`` owner unless a class declares it.
    validation_feeds_loaded_input: ClassVar[bool] = True

    #: Whether the data-consistency measurement is derived from the loaded input, so a
    #: validation twin that corrupts that input corrupts the DC measurement with it.
    dc_measures_loaded_input: ClassVar[bool] = False
    #: Attributes a validation step writes that a held-out level must not leave behind;
    #: ``held_out_pass._detached`` snapshots and restores them around the levels.
    held_out_restores: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "validation_feeds_loaded_input" not in cls.__dict__:
            cls.validation_feeds_loaded_input = _feeds_loaded_input(cls)
            _DERIVED_FEED_FLAGS.add(cls)

    held_out_level_blocker = classmethod(_capabilities.held_out_level_blocker)
    held_out_level = _capabilities.held_out_level
    hallucination_test_blocker = classmethod(_capabilities.hallucination_test_blocker)

    def __init__(
        self,
        env: TrainingEnvironment,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        """Initialize the base training strategy.

        Args:
            env: The training environment containing configuration and services (REQUIRED).
            **kwargs: Additional keyword arguments.
                logging_service: Optional logging service injection.

        Raises:
            TypeError: If env is None.
            ValueError: If configuration is missing required sections.

        Note:
            Phase 2 Migration: Requires TrainingEnvironment (frozen, immutable).
            Legacy device= and state= parameters removed.
        """
        # Abstract base — concrete strategies must subclass and implement
        # ``_compute_losses_impl``. We can't mark that method ``@abstractmethod``
        # (≈14 concrete strategies legitimately override ``_compute_losses`` /
        # ``train_step`` instead and would be falsely blocked), so guard direct
        # instantiation here: fail loudly at construction rather than defer to a
        # call-time NotImplementedError (CLAUDE.md #9 — fail at the earliest point).
        if type(self) is BaseTrainingStrategy:
            raise TypeError(
                "BaseTrainingStrategy is abstract; instantiate a concrete "
                "subclass that implements _compute_losses_impl."
            )

        super().__init__(env=env, **kwargs)

        # SSOT: config from environment
        self.config = self.env.config

        # Modules this strategy builds itself, see register_owned_module (#2629).
        self._owned_modules: dict[str, nn.Module] = {}
        self._owned_wrappers: dict[str, nn.Module] = {}


        # Initialize logging service (DI or from kwargs)
        if "logging_service" in kwargs:
            self.logging_service = kwargs.pop("logging_service")  # type: ignore
        else:
            from spectramr.domain.interfaces.service_interfaces import ILoggingService
            from spectramr.infrastructure.di.di_container import resolve_service

            try:
                self.logging_service = resolve_service(ILoggingService)
            except ValueError:
                self.logging_service = None

        # Initialize metrics service (DI or from kwargs)
        if "metrics_service" in kwargs:
            self.metrics_service = kwargs.pop("metrics_service")  # type: ignore
        else:
            from spectramr.domain.interfaces.service_interfaces import IMetricsService
            from spectramr.infrastructure.di.di_container import resolve_service

            try:
                self.metrics_service = resolve_service(IMetricsService)
            except ValueError:
                self.metrics_service = None

            # FALLBACK: If resolve_service returns None, try to get it from container attribute.
            # Narrow except to ValueError (DIContainer.resolve raises ValueError when a
            # service is unregistered or abstract). Any other exception (RuntimeError for
            # circular dependency, AttributeError, etc.) indicates a real wiring bug and
            # must propagate per CLAUDE.md #9 (no silent fallbacks).
            if self.metrics_service is None and hasattr(self, "container"):
                try:
                    self.metrics_service = self.container.resolve(IMetricsService)
                except ValueError:
                    self.metrics_service = None  # genuine "not registered" path

            # DEBUG: Log if metrics_service is None (indicates DI issue)
            if self.metrics_service is None and hasattr(self, "logging_service"):
                self.logging_service.log_warning(
                    "[BaseStrategy] metrics_service is None - validation images will NOT be saved. "
                    "This typically means IMetricsService was not registered in the DI container."
                )

        # Config is already validated by Pydantic; direct access safe
        opt_config = self.config.optimization
        enable_clip = opt_config.gradient.clip.enabled
        # Use gradient_clip_value as the SSOT for max_grad_norm
        max_grad_norm = (
            opt_config.gradient.clip.value if opt_config.gradient.clip.value is not None else 1.0
        )

        self.amp_policy = AMPPolicy(
            max_grad_norm=max_grad_norm,
            enable_gradient_clipping=enable_clip,
        )
        self.metrics_reporter = MetricsReporter()

        # Physics and Domain resolution (SSOT: model and physics sections)
        model_domain = self.config.model.target_domain or "image"

        physics_config = self.config.physics
        physics_kspace = (
            physics_config.kspace.enable_kspace_recon
            if physics_config and physics_config.kspace
            else False
        )
        is_complex = (str(model_domain).lower() == "kspace") or physics_kspace

        # Thread optimization.precision.dtype into the AMP policy (pitfall #15: the
        # knob was previously inert and precision was hardcoded fp16).
        amp_enabled, amp_precision = resolve_amp_precision(
            opt_config.precision.enabled, opt_config.precision.dtype
        )
        # Under FSDP the shards run in the FSDP-resolved precision; fp16 there needs the
        # scaler even when optimization.precision is off. Model-parallel peers hold
        # different grads, so their non-finite flag is all-reduced too.
        parallel = getattr(self.config, "parallel", None)
        sharded_grads = needs_cross_rank_inf_flag(parallel)
        if getattr(parallel, "strategy", None) == "fsdp":
            from spectramr.infrastructure.distributed.fsdp_wrap import resolve_fsdp_precision

            if resolve_fsdp_precision(parallel.fsdp, opt_config.precision) == "fp16":
                amp_enabled, amp_precision = True, "fp16"

        self.logging_service.log_info(
            f"[Mixed Precision] enabled={amp_enabled} precision={amp_precision} "
            f"(precision.dtype={opt_config.precision.dtype}, "
            f"precision.enabled={opt_config.precision.enabled}) | enable_complex_support={is_complex} "
            f"(domain={model_domain}, kspace_recon={physics_kspace}) | "
            f"inf_flag={'world' if sharded_grads else 'local'}"
        )

        amp_config = MixedPrecisionConfig(
            enabled=amp_enabled,
            precision=amp_precision,
            optimize_memory=True,
            loss_scaling=1024.0,
            dynamic_loss_scaling=True,
            enable_complex_support=is_complex,
            sharded_grads=sharded_grads,
        )
        self.amp_helper = MixedPrecisionIntegrationHelper(amp_config, self.device)
        self.amp_helper.configure_model_for_amp(self.generator_model)
        if self.discriminator_model is not None:
            self.amp_helper.configure_model_for_amp(self.discriminator_model)

        from ..utils.strategy_context import create_strategy_context

        # Use environment losses if available (from environment context)
        losses = getattr(self.env, "losses", {}) or {}

        self.context = create_strategy_context(
            device=self.device,
            config=self.config,
            complex_handler=ComplexTensorHandler(),
            loss_fn=losses,
        )

        self._g_losses_pool: dict[str, torch.Tensor] = {}
        self._d_losses_pool: dict[str, torch.Tensor] = {}
        self._loss_dict_reuse: dict[str, torch.Tensor] = {}
        self._all_losses_tensor: dict[str, torch.Tensor] = {}

        # Read the declared field directly. The old `hasattr(opt_config,
        # "gradient_accumulation_steps")` guard went permanently False when the
        # key folded to `optimization.gradient.accumulation_steps`, which pinned
        # accumulation to 1 for every arm regardless of config.
        self._acc_steps: int = max(1, int(opt_config.gradient.accumulation_steps))

        from spectramr.infrastructure.training.step_executor import StepExecutor

        # Check if memory monitoring is enabled in config
        memory_monitoring = self.config.optimization.memory.enable_monitoring

        self.step_executor = StepExecutor(
            amp_helper=self.amp_helper,
            amp_policy=self.amp_policy,
            gradient_accumulation_steps=self._acc_steps,
            enable_memory_monitoring=memory_monitoring,
            activation_offload=opt_config.gradient.activation_offload,
        )

        # Resolved lazily by `_weight_table` (the per-name cache is gone: the SSOT
        # resolves EVERY declared weight once, so there is nothing left to memoize).
        self._loss_weight_table: LossWeightTable | None = None

        self._build_adapter_chains()
        self._refuse_unconsumed_data_consistency()
        self._refuse_unapplied_r1()
        self._refuse_unread_critic_knobs()
        self._refuse_undeliverable_held_out()

        # Call the strategy-specific setup hook.
        # A hook is NOT idempotent when it adds an optimizer param group or builds a module,
        # so a strategy must not call it again; the ones that still do are baselined in
        # test_no_double_strategy_setup.py.
        self._parameter_penalty = ParameterPenaltyHook.for_strategy(self)
        self._setup_strategy_specific_components()
        # Every strategy's generator, not only those whose loss runs through _compute_losses.
        self._ensure_input_contract_guard()

    _refuse_unconsumed_data_consistency = _refusals._refuse_unconsumed_data_consistency
    _refuse_unapplied_r1 = _refusals._refuse_unapplied_r1
    _refuse_unread_critic_knobs = _refusals._refuse_unread_critic_knobs
    _refuse_undeliverable_held_out = _refusals._refuse_undeliverable_held_out
    _build_adapter_chains = _adapter_chains._build_adapter_chains
    _sync_schedulers_after_param_group_addition = _adapter_chains._sync_schedulers_after_param_group_addition

    def _setup_strategy_specific_components(self) -> None:
        """Hook for subclasses to initialize strategy-specific components.

        Override this method to set up strategy-specific resources like:
        - Custom loss functions (e.g., LPIPS, FID calculator)
        - Physics simulators (e.g., Bloch equation solver)
        - Specialized networks (e.g., VAE encoder, diffusion scheduler)
        - Additional optimizers

        This method is called during __init__() after common components are initialized.

        Example:
            >>> def _setup_strategy_specific_components(self):
            ...     self._lpips_loss = LPIPS(net='vgg').to(self.device, non_blocking=True)
            ...     self._bloch_simulator = BlochSimulator(config=self.config.physics)
        """

    apply_adapters = _adapter_chains.apply_adapters

    def on_epoch_start(self, epoch: int) -> None:
        """Hook called at the start of each epoch.

        Args:
            epoch: The index of the epoch about to start (0-indexed).
        """
        pass

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        """Hook called at the end of each epoch.

        Args:
            epoch: The index of the epoch that just finished.
            metrics: Dictionary of aggregated metrics for the epoch.
        """
        pass

    def on_validation_start(self) -> None:
        """Hook called at the start of the validation phase."""
        pass

    def note_skipped_validation(self) -> None:
        """Count a validation pass a test-only run leaves out, if the strategy counts passes."""

    def on_validation_end(self, metrics: dict[str, float]) -> None:
        """Hook called at the end of the validation phase.

        Args:
            metrics: Dictionary of aggregated validation metrics.
        """
        pass

    _ensure_image_domain_target = _input_contract._ensure_image_domain_target

    #: The live snapshot session, set by the training loop; ``None`` when snapshots are off.
    snapshot_session: Any = None
    _snapshot_view_policy: Any = None

    _snapshot_views = _snapshots._snapshot_views
    save_debug_snapshot = _snapshots.save_debug_snapshot
    _prepared_image_keys = _snapshots._prepared_image_keys
    _snapshot_context = _snapshots._snapshot_context
    _snapshot_mask_pattern = _snapshots._snapshot_mask_pattern
    _snapshot_provenance = _snapshots._snapshot_provenance

    #: Which split the snapshots being written right now came from. Class
    #: default is the training path; a validation path declares its own via
    #: :meth:`snapshot_source`. Not derived from ``torch.is_grad_enabled()`` or
    #: ``model.training`` -- both are toggled by diagnostics that are still on
    #: the train path, so neither can carry a correctness claim.
    _snapshot_phase: str = "train"

    snapshot_source = _snapshots.snapshot_source
    _capture_model_output = _snapshots._capture_model_output
    _ensure_input_contract_guard = _input_contract._ensure_input_contract_guard
    _declare_model_input = _input_contract._declare_model_input

    _parameter_penalty: ParameterPenaltyHook | None = None  # set in __init__ from fine_tune.anchor
    applies_parameter_penalty = True  # this train_step's closure calls the fine_tune.anchor hook

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Template method returning the generator step closures for the Trainer.

        Returns a list containing the optimization configuration for the generator.
        Subclasses should typically override `_compute_losses_impl`.

        Note:
            On a snapshot step it records ``prepare/input_prepared``; the session
            records the batch and the forward hooks the model input and output.
        """
        # Unpack batch if lr/hr not provided
        if input_batch is None or target_batch is None:
            lr, hr = self._unpack_batch(batch)
            input_batch = pick_present(input_batch, lr)
            target_batch = pick_present(target_batch, hr)


        # Ensure model is in training mode
        if not self.generator_model.training:
            self.generator_model.train()
        if self.discriminator_model is not None and not self.discriminator_model.training:
            self.discriminator_model.train()

        input_batch_prepared = (
            self._prepare_model_input(input_batch) if self.prepares_model_input else input_batch
        )
        pre_model_shape = None if input_batch_prepared is None else input_batch_prepared.shape
        # pre_model and pre_loss_target run before the complex->real guards below, so a
        # k-space adapter's complex output is still complex when the guard sees it.
        input_batch_prepared = apply_pre_model(self.adapter_chains, input_batch_prepared)
        target_batch = apply_pre_loss_target(self.adapter_chains, target_batch)

        # [FIX] Complex→Real guard: standard nn.Conv2d and GroupNorm have no
        # CUDA kernels for ComplexFloat tensors (crashes with NotImplementedError).
        # Convert complex64 [B,C,H,W] → real-stacked float32 [B,2C,H,W].
        # See docs/DOMAIN_HANDLING_RULES.md, Rule 5.
        # IMPORTANT: Convert BOTH input AND target to prevent 'mse_cuda not
        # implemented for ComplexFloat' in loss computation.
        if input_batch_prepared is not None and torch.is_complex(input_batch_prepared):
            if not hasattr(self, "_complex_guard_logged"):
                logger.info(
                    "[ComplexGuard] Complex input detected (dtype=%s, shape=%s). "
                    "Converting to real-interleaved [B,2C,H,W] for nn.Conv2d compatibility.",
                    input_batch_prepared.dtype,
                    input_batch_prepared.shape,
                )
                self._complex_guard_logged = True
            # Interleaved layout [R0,I0,R1,I1,...] matches ComplexToRealTransform and
            # all downstream consumers (data_consistency_layer, normalization, attention).
            input_batch_prepared = interleave_complex_channels(input_batch_prepared)

        if target_batch is not None and torch.is_complex(target_batch):
            if not hasattr(self, "_complex_target_guard_logged"):
                logger.info(
                    "[ComplexGuard] Complex target detected (dtype=%s, shape=%s). "
                    "Converting to real-interleaved [B,2C,H,W] for loss compatibility.",
                    target_batch.dtype,
                    target_batch.shape,
                )
                self._complex_target_guard_logged = True
            target_batch = interleave_complex_channels(target_batch)

        # Strict channel guard: a width mismatch raises rather than being
        # adapted, because a 1x1 conv or zero-pad over multi-coil k-space destroys
        # the physics. Skipped for strategies that build the model input
        # themselves, where ``input_batch_prepared`` is not what the model sees.
        _builds_own_model_input = self.builds_own_model_input()
        if (
            input_batch_prepared is not None
            and hasattr(self.config.model, "in_channels")
            and not _builds_own_model_input
        ):
            expected_ch = self.config.model.in_channels
            actual_ch = input_batch_prepared.shape[1]
            if actual_ch != expected_ch:
                raise ValueError(
                    f"[DomainMismatch] Model expects {expected_ch} input channels, "
                    f"but dataset provided {actual_ch} channels. "
                    "Please configure coil combination (e.g., RSS or SENSE) in your experiment "
                    "or ensure the dataset matches the model's expected domain."
                )

        # Target width guard. Its exemptions (a strategy that builds its own input, or a
        # distributional head that validates its own channel contract) have one owner.
        if (
            target_batch is not None
            and hasattr(self.config.model, "out_channels")
            and not _builds_own_model_input
        ):
            expected_target_ch = self.config.model.out_channels
            actual_target_ch = target_batch.shape[1]
            if (
                actual_target_ch != expected_target_ch
                and type(self).target_width_guard_deferral(self.config) is None
            ):
                raise ValueError(
                    f"[DomainMismatch] Model outputs {expected_target_ch} channels, "
                    f"but target dataset provided {actual_target_ch} channels. "
                    "Cannot reconcile shape for loss computation."
                )

        if snapshot_trace.is_active():
            from spectramr.infrastructure.training.snapshot.session import loader_compressed
            from spectramr.infrastructure.training.strategies.mixins.validation_context import (
                batch_tensor,
            )
            from spectramr.infrastructure.training.utils.coil_scoring_basis import (
                UNWHITENER_KEY,
                kspace_to_raw_basis,
            )

            # target in raw coils; input_prepared stays in the basis the model sees.
            prepared = {
                "input_prepared": input_batch_prepared,
                "target": kspace_to_raw_basis(target_batch, batch_tensor(batch, UNWHITENER_KEY)),
            }
            snapshot_trace.record(
                "prepare",
                "input_prepared",
                prepared,
                views=self._snapshot_views(
                    prepared,
                    log_scaled_keys=loader_compressed(batch, set(prepared)),
                    image_keys=self._prepared_image_keys(),
                ),
                params={"epoch": int(epoch)},
            )

        post_model_context = PostModelContext(
            input_shape=None if pre_model_shape is None else tuple(pre_model_shape),
            target_shape=None if target_batch is None else tuple(target_batch.shape),
        )

        # Build closure that performs the forward pass and loss computation
        def g_closure() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            # Set per closure, so a closure run later still sees its own batch's shapes.
            self._post_model_context = post_model_context
            losses, metrics_tensor = self._compute_losses(
                input_batch_prepared, target_batch, epoch, batch=batch, **kwargs
            )
            loss_total = losses.get("g_total_loss")
            if loss_total is None:
                loss_total = losses.get("g_loss_total")
                if loss_total is None:
                    raise RuntimeError("No g_total_loss or g_loss_total found in losses dict.")

            if self._parameter_penalty is not None:
                loss_total, penalty_log = self._parameter_penalty.apply(loss_total)
                losses = {**losses, **penalty_log}

            # Save detailed components for metric tracking (detached)
            # Use safe detach to handle both Tensors and non-tensor scalars
            detached_losses = {
                k: v.detach() if hasattr(v, "detach") else v for k, v in losses.items()
            }
            self._last_step_metrics = self._handle_anomalies(detached_losses, metrics_tensor, epoch)

            return loss_total

        step_config = {
            "optimizer": self.env.opt_g,
            "closure": g_closure,
            "model": self.generator_model,
            "name": "generator",
        }

        return [step_config]

    get_last_metrics = _step_metrics.get_last_metrics
    declared_metric_keys = _step_metrics.declared_metric_keys
    drain_window_metrics = _step_metrics.drain_window_metrics

    # ------------------------------------------------------------------
    # Strategy-owned learnable state (checkpoint round-trip)
    # ------------------------------------------------------------------
    #
    # A strategy is NOT an ``nn.Module``, but several strategies build their own
    # learnable modules / parameters (e.g. the inline ``BeltramiSFCBlock`` in
    # ``adaptive_sfc_hssc``, ``spin_sde``'s diffusion ``nn.Parameter``, the ib_vf
    # critics, ``mri_slam`` trajectory deltas) and register them on ``opt_g`` via
    # ``add_param_group`` so they train. The checkpoint path persists only
    # ``env.generator``; without the seam below those weights are NOT saved, so a
    # resume re-inits them randomly while the optimizer state — keyed by parameter
    # INDEX, not value — is restored against the fresh weights (a silent corrupt
    # resume). These methods round-trip that owned state as a sibling checkpoint
    # key. See ``docs/strategy_owned_state_checkpointing_design_2026_06.rst``.

    _env_owned_param_ids = _owned_state._env_owned_param_ids
    strategy_state_dict = _owned_state.strategy_state_dict
    _stateful_losses = _owned_state._stateful_losses
    owned_modules = _owned_state.owned_modules
    register_owned_module = _owned_state.register_owned_module
    call_owned = _owned_state.call_owned
    inner_for_call = _owned_state.inner_for_call
    forward_of = _owned_state.forward_of
    checkpoint_models = _owned_state.checkpoint_models
    _materialize_owned_state = _owned_state._materialize_owned_state
    check_strategy_state = _owned_state.check_strategy_state
    _check_loss_states = _owned_state._check_loss_states
    load_strategy_state_dict = _owned_state.load_strategy_state_dict

    def checkpoint_ops_state(self) -> dict[str, Any]:
        """Tensors to write under the checkpoint's ``ops`` part, keyed by producer name; declare them in ``capabilities.writes_ops``."""
        return {}

    # ------------------------------------------------------------------
    # Hook methods for subclasses to override
    # ------------------------------------------------------------------

    _resolve_legacy_batch = staticmethod(_loss_orchestration._resolve_legacy_batch)

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses for the training step (strategy-specific implementation).

        This is the primary extension point for custom training strategies. Subclasses
        must implement this method to define their specific loss computation logic.

        Args:
            input_batch: Input tensor (typically low-resolution or undersampled MRI data).
                Shape: (B, C, H, W) for 2D or (B, C, D, H, W) for 3D.
            target_batch: Target tensor (typically fully-sampled or high-resolution MRI).
                Shape: Same as input_batch.
            epoch: Current training epoch (0-indexed), useful for curriculum learning.
            **kwargs: Additional keyword arguments that may include:
                - batch: Original batch dict from DataLoader (for metadata access).
                - step: Global training step counter.
                - model: Generator model (nn.Module).

        Returns:
            Dictionary of loss tensors with string keys. MUST include:
                - 'g_total_loss': Scalar tensor for total generator loss (used for backward).
                - Additional component losses (e.g., 'loss_l1', 'loss_perceptual', 'loss_adversarial').

            All tensors must:
                - Be scalar (0-dimensional) or single-element tensors.
                - Require gradients (for loss components contributing to backprop).
                - Be on the same device as input_batch.

        Raises:
            NotImplementedError: If subclass does not implement this method.
            RuntimeError: If loss computation fails (e.g., NaN/Inf values, shape mismatches).

        Note:
            - This method is called within an autocast context (for AMP).
            - DO NOT call .backward() here - the step executor owns backward and step.
            - Return raw loss tensors, not .item() values.
            - Use self.config.losses.* for loss weights (SSOT principle).

        Example:
            >>> def _compute_losses_impl(self, input_batch, target_batch, epoch, **kwargs):
            ...     model = kwargs.get('model', self.generator_model)
            ...     pred = model(input_batch)
            ...
            ...     loss_l1 = F.l1_loss(pred, target_batch)
            ...     loss_l2 = F.mse_loss(pred, target_batch)
            ...
            ...     # Weighted combination
            ...     g_total_loss = (
            ...         self.config.losses.reconstruction.lambda_l1 * loss_l1 +
            ...         self.config.losses.reconstruction.lambda_l2 * loss_l2
            ...     )
            ...
            ...     return {
            ...         'g_total_loss': g_total_loss,
            ...         'loss_l1': loss_l1,
            ...         'loss_l2': loss_l2,
            ...     }
        """
        raise NotImplementedError("Subclasses must implement _compute_losses_impl")

    sync_scheduled_loss_weights = _loss_orchestration.sync_scheduled_loss_weights
    _compute_losses = _loss_orchestration._compute_losses
    _handle_anomalies = _loss_orchestration._handle_anomalies

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    _weight_table = property(_loss_weights._weight_table)
    _declared_loss_keys = property(_loss_weights._declared_loss_keys)
    _warmup_gated_loss_keys = property(_loss_weights._warmup_gated_loss_keys)
    _log_loss_objective = _loss_weights._log_loss_objective
    _ensure_declared_losses_present = _loss_weights._ensure_declared_losses_present
    _get_loss_weight = _loss_weights._get_loss_weight
    _live_loss_weight = _loss_weights._live_loss_weight
    _live_weight_is_declared = _loss_weights._live_weight_is_declared
    _optional_live_weight = _loss_weights._optional_live_weight
    _live_or_static_weight = _loss_weights._live_or_static_weight
    _verify_strategy_config = _loss_weights._verify_strategy_config
    _log_config_features = _loss_weights._log_config_features
    _get_gradient_clipping_config = _gradient_clipping._get_gradient_clipping_config
    _get_gradient_logging_config = _gradient_clipping._get_gradient_logging_config
    _compute_gradient_norm = _gradient_clipping._compute_gradient_norm
    _check_and_log_gradient_anomalies = _gradient_clipping._check_and_log_gradient_anomalies
    _clip_and_log_gradients = _gradient_clipping._clip_and_log_gradients


# The base's own value follows the same rule, so its subclasses look past it to the owner.
BaseTrainingStrategy.validation_feeds_loaded_input = _feeds_loaded_input(BaseTrainingStrategy)
_DERIVED_FEED_FLAGS.add(BaseTrainingStrategy)
