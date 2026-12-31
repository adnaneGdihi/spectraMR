"""DomainAdaptation Training Strategy Module

This module contains DomainAdaptation training strategies.
"""

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.contexts import TrainingEnvironment
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedGANLossComputer
from spectramr.models.losses.static_weight import static_loss_weight

from .base import BaseTrainingStrategy
from .engine import LossTerm, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, own_loss_computer

logger = logging.getLogger(__name__)


class DomainAdaptationTrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Cross-field-strength MRI synthesis trained on paired source-domain batches.

    The strategy has no domain head: ``losses.gan.lambda_domain > 0`` raises. Gradient-reversal
    domain alignment lives in the CycleGAN strategy (``losses.gan.domain_grl``).

    Attributes:
        loss_computer: UnifiedGANLossComputer for multi-term loss aggregation
    """

    #: Loss ownership (image_losses reach the objective through the GAN loss computer).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True

    capabilities = StrategyCapabilities(
        paradigm="adaptation",
        lifecycle_stage=LifecycleStage.ADAPT,
        required_witnesses=("adapt_stage_declares_parent",),
    )

    inference_family: ClassVar[str | None] = "domain_adaptation"
    #: Neither train_step nor validation_step runs _prepare_model_input: both feed the input as loaded.
    prepares_model_input: ClassVar[bool] = False

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(env=env, **kwargs)

        # Initialize strategy-specific components using unified loss computer
        self.loss_computer = UnifiedGANLossComputer(
            config=self.config, device=self.device, losses=self.env.losses
        )
        self._setup_strategy_specific_components()

        lambda_domain = static_loss_weight(self._weight_table, "lambda_domain")
        if lambda_domain > 0:
            raise ValueError(
                f"losses.gan.lambda_domain={lambda_domain} > 0 but {type(self).__name__} has no "
                "domain head; set it to 0.0, or use training.strategy_class 'cyclegan' with "
                "losses.gan.domain_grl.enabled: true."
            )

    def _setup_strategy_specific_components(self) -> None:
        """Initialize domain adaptation-specific components and perform
        validation."""
        self._verify_strategy_config()
        self._log_config_features(self.logging_service)

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """No term of its own: every loss is the GAN computer's, gated by the live iteration."""
        return replace(step, iteration=resolve_loop_iteration(self)), ()

    _step_computer = own_loss_computer

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return PreparedInputs(
            step.input_batch.to(self.device, non_blocking=True),
            batch_context={"target": step.target_batch.to(self.device, non_blocking=True)},
        )

    def unpack_balancer_batch(self, item: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Unpack a :class:`Balancer`-emitted item into (input, target).

        Phase 7 adapter (~Amendment G follow-up). The site balancer emits:

        - round_robin: ``{"domain": str, "batch": <loader-batch>}``
        - stratified / concat: ``{<domain_name>: <loader-batch>, ...}``

        For DA, the contract is: the source-domain batch carries paired
        (input, target); target-domain batches carry input only. This
        helper returns the first paired batch found among the dict entries.

        Single-loader (non-Balancer) batches pass through unchanged.

        Returns:
            ``(input, target)`` from the source-domain batch when both
            are present; ``(target_input, None)`` when only the target
            domain batch is present (unsupervised adaptation step).
        """
        # Pass-through for non-Balancer batches.
        if not isinstance(item, dict):
            return self._unpack_batch(item)

        # Round-robin shape: {"domain": "src"|"tgt", "batch": ...}
        if set(item.keys()) == {"domain", "batch"}:
            inner_in, inner_tgt = self._unpack_batch(item["batch"])
            return inner_in, inner_tgt

        # Stratified/concat: dict keyed by domain name. Prefer 'source'
        # if present; otherwise take the first paired key. Fall back to
        # input-only when no domain has a target.
        domain_names = [n for n in ("source", "src", "labeled") if n in item] + [
            k for k in item.keys() if k not in ("source", "src", "labeled")
        ]
        for name in domain_names:
            inner_in, inner_tgt = self._unpack_batch(item[name])
            if inner_in is not None and inner_tgt is not None:
                return inner_in, inner_tgt
        # No paired batch — return first input we can find.
        for v in item.values():
            inner_in, _ = self._unpack_batch(v)
            if inner_in is not None:
                return inner_in, None
        return None, None

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Optimized training step using closures for Trainer integration."""
        if input_batch is None or target_batch is None:
            # Phase 7: when the trainer is fed by a multi-domain Balancer,
            # batch is a domain-tagged dict — route through the adapter.
            if isinstance(batch, dict) and (
                "domain" in batch or any(isinstance(v, (dict, list, tuple)) for v in batch.values())
            ):
                input_batch, target_batch = self.unpack_balancer_batch(batch)
            else:
                input_batch, target_batch = self._unpack_batch(batch)


        iteration = kwargs.get("iteration", 0)

        # Generator Closure
        def g_closure() -> torch.Tensor:
            # #1190: this closure calls ``_compute_losses_impl`` DIRECTLY, so it
            # bypasses the ``_compute_losses`` wrapper that normally emits the
            # ``model_output`` debug snapshot. Arm it here instead. The module is
            # ``env.generator`` -- the same one the step config below declares --
            # named explicitly rather than defaulted, so the site states which
            # module its snapshot describes.
            with self._capture_model_output(
                module=self.env.generator,
                input_batch=input_batch,
                target_batch=target_batch,
                step=iteration,
                batch=batch,
            ):
                losses = self._compute_losses_impl(input_batch, target_batch, epoch, **kwargs)
            total_loss = losses["g_total_loss"]

            # Store metrics for reporting as DETACHED tensors (no host transfer).
            # The old per-key ``v.item()`` fired one blocking GPU→CPU sync per loss
            # key EVERY step; the reporting path converts to float once, later and
            # throttled (base ``_last_step_metrics`` float() boundary), exactly as
            # the adversarial / cycle-Bloch closures already do.
            self._last_step_metrics = {
                k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in losses.items()
            }
            return total_loss

        return [
            {
                "name": "generator",
                "closure": g_closure,
                "optimizer": self.env.opt_g,
                "model": self.env.generator,
            }
        ]

    def compute_metrics(
        self,
        hr_fakes: torch.Tensor,
        hr_reals: torch.Tensor,
    ) -> dict[str, float]:
        """Compute evaluation metrics."""
        # [Refactor] Use SSOT ValidationMetricsComputer
        computer = self._get_validation_metrics_computer(self.config)

        with torch.no_grad():
            if hr_fakes.dim() == 5 and hr_reals.dim() == 5:
                # 3D evaluation - flatten spatial dimensions
                # (B, C, H, W, D) -> (B, C, H*W*D) or similar for metrics?
                # Computer usually expects (B, C, H, W).
                # If we flatten to (B, C, -1), it becomes (B, C, N).
                # Standard metrics might expect image-like shapes.
                # Best effort: flatten 3D to large 2D-like strip or just pass as is if computer supports it?
                # Legacy code flattened: view(B, C, -1).
                # If we pass (B, C, L), metrics need to handle 1D spatial.
                generated_flat = hr_fakes.view(hr_fakes.shape[0], hr_fakes.shape[1], -1)
                target_flat = hr_reals.view(hr_reals.shape[0], hr_reals.shape[1], -1)
                # We assume computer's underlying metrics can handle this shape (or legacy did)
                # Actually standard torchmetrics usually handle (B, C, ...) generic.
                metrics = computer.compute(generated_flat, target_flat)
            else:
                # Standard 2D evaluation
                metrics = computer.compute(hr_fakes, hr_reals)

        return metrics

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Performs validation step with evaluation metrics."""
        batch = (input_batch, target_batch)
        if input_batch is None or target_batch is None:
            input_batch, target_batch = self._unpack_batch(batch)

        lr_reals = input_batch
        hr_reals = target_batch

        self.env.generator.eval()
        # Generate fake images
        hr_fakes = self.env.generator(lr_reals)

        # Ensure tensors are on the same device
        if hr_fakes.device != hr_reals.device:
            hr_fakes = hr_fakes.to(hr_reals.device)

        # Standardized Metric Computation
        # ``validation`` is optional, so this must be guarded -- the shape every
        # sibling strategy already uses (``vae.py``, ``gan.py``,
        # ``field_cocycle_strategy.py``, ``graph_cold_diffusion_strategy.py``).
        # Unguarded, an arm with no ``validation:`` block raised
        # ``AttributeError: 'NoneType' object has no attribute 'scoring'`` inside
        # the validation forward, which the loop reports only as "all N validation
        # batch(es) raised an exception" -- the cause named nowhere in the message.
        _val_config = getattr(self.config, "validation", None)
        compute_img_metrics = _val_config.scoring.enable_image_metrics if _val_config else True

        metrics = {}
        if compute_img_metrics:
            # Use existing helper which uses EvaluationMetrics but lacks prefix
            raw_metrics = self.compute_metrics(hr_fakes, hr_reals)
            # Apply prefix
            for k, v in raw_metrics.items():
                metrics[f"val_{k}"] = v

        return metrics


__all__ = ["DomainAdaptationTrainingStrategy"]
