"""
Adversarial Mixin Module

This module contains the AdversarialMixin for GAN-based training logic.
"""

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from spectramr.infrastructure.training.optimization_utils import (
    AsyncMetricsReporter,
    OptimizationMetrics,
)
from spectramr.infrastructure.training.strategy_helpers import (
    StrategyInitializationHelper,
)
from spectramr.infrastructure.training.utils.metric_windows import CriticDiagnosticsWindow
from spectramr.models.losses.computers import UnifiedGANLossComputer
from spectramr.models.losses.critic_diagnostics import critic_diagnostic_columns

if TYPE_CHECKING:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

logger = logging.getLogger(__name__)


def _resolve_disc_updates(config: Any, *, iteration: int) -> int:
    """Return the discriminator updates to run at ``iteration``.

    ``losses.gan.disc_updates`` critic updates on every
    ``losses.gan.disc_update_interval``-th iteration and none between, so every
    strategy that builds a critic step takes its cadence from here.

    v6.0 SSOT path: ``config.losses.gan.disc_updates``. Reading a
    top-level ``config.disc_updates`` is the legacy flat-config pattern
    (CLAUDE.md pitfall #1) and silently falls back to 1 on a v6.0
    config because ``extra="forbid"`` rejects the unknown top-level
    field — see ``TODO/audit/05_strategies_core_mixins_builders.md`` F10.

    Raises:
        ValueError: if ``config.losses.gan`` is not configured. Any
            adversarial-mixin caller has a GAN strategy in MRO and must
            ship a populated ``losses.gan`` block.
    """
    _losses = getattr(config, "losses", None)
    gan_losses = getattr(_losses, "gan", None)
    if gan_losses is None:
        raise ValueError(
            "AdversarialMixin requires `config.losses.gan` to be set. "
            "Add a `losses.gan:` block to the YAML (the canonical home "
            "for `disc_updates`, `gan_loss_type`, R1 schedule, etc.)."
        )
    if int(iteration) % int(gan_losses.disc_update_interval):
        return 0
    return int(gan_losses.disc_updates)


def set_critic_trainable(critic: Any, trainable: bool) -> None:
    """Freeze or unfreeze the critic for the step whose closure is running.

    Called at closure entry and never restored on exit: the trainer runs
    ``backward`` only AFTER the closure returns, so a scoped restore would
    re-open the critic before the generator's loss writes into ``critic.grad``
    (and, under DeepSpeed, into the critic engine's reduce buckets). The critic
    step re-enables its own parameters at entry, so the state is always the
    one the next backward needs.
    """
    if isinstance(critic, nn.Module):
        critic.requires_grad_(trainable)


def run_keeping_critic_metrics(strategy: Any, closure: Callable[[], Any]) -> Any:
    """Run a generator closure that replaces ``_last_step_metrics``; keep the critic's ``d_*`` rows.

    The critic closure runs first and writes its losses into the step metrics. A base
    generator closure then assigns a fresh dict, which left every ``d_*`` column empty.
    """
    critic = {k: v for k, v in strategy._last_step_metrics.items() if k.startswith("d_")}
    result = closure()
    strategy._last_step_metrics = {**critic, **strategy._last_step_metrics}
    return result


def attach_critic_window(strategy: Any, adversarial: Any) -> CriticDiagnosticsWindow | None:
    """Add a critic-diagnostics window for the columns ``adversarial`` defines, or none.

    ``adversarial`` is the module whose discriminator loss ``UnifiedGANLossComputer`` runs, so
    the declared columns are exactly the ones its critic step fills.
    """
    columns = critic_diagnostic_columns(adversarial)
    if not columns:
        return None
    window = CriticDiagnosticsWindow(columns, strategy.device)
    strategy._metric_windows = (*getattr(strategy, "_metric_windows", ()), window)
    return window


def record_critic_diagnostics(
    window: CriticDiagnosticsWindow | None, d_out: Any, discriminator: Any
) -> None:
    """Add one critic step's ``LossOutput.metrics`` to ``window``, on a training step only."""
    if window is None or not torch.is_grad_enabled():
        return
    if not getattr(discriminator, "training", False):
        return
    window.update(getattr(d_out, "metrics", None) or {})


def assemble_adversarial_step_configs(
    *,
    num_d_updates: int,
    d_closure_factory: "Callable[[], Callable[[], torch.Tensor]]",
    g_closure: "Callable[[], torch.Tensor]",
    discriminator: "nn.Module",
    generator: "nn.Module",
    opt_d: Any,
    opt_g: Any,
) -> list[dict[str, Any]]:
    """N discriminator step-configs, then exactly one generator step-config.

    THE cadence, in one place: ``GANTrainingStrategy.train_step`` is its only caller.

    ``d_closure_factory`` is called once per discriminator update rather than
    reused, because each step needs its own closure over a fresh forward pass.
    """
    step_configs: list[dict[str, Any]] = [
        {
            "optimizer": opt_d,
            "closure": d_closure_factory(),
            "model": discriminator,
            "name": "discriminator",
        }
        for _ in range(num_d_updates)
    ]
    step_configs.append(
        {
            "optimizer": opt_g,
            "closure": g_closure,
            "model": generator,
            "name": "generator",
        }
    )
    return step_configs


class AdversarialMixin:
    """Mixin for adversarial training (GAN) logic."""

    def setup_adversarial(self: "BaseTrainingStrategy") -> None:
        """Initialize adversarial components."""
        if hasattr(self, "_verify_strategy_config"):
            self._verify_strategy_config()

        if hasattr(self, "_log_config_features") and hasattr(self, "logging_service"):
            self._log_config_features(self.logging_service)

        config = self.env.config if hasattr(self, "env") and self.env else self.state.config
        device = self.device

        self.loss_computer = UnifiedGANLossComputer(
            config=config,
            device=device,
            losses=self.env.losses,
        )

        # Announce the objective from the loss-weight SSOT, not the ``enable_*`` /
        # ``lambda_*`` pairs (#1918, #1919). The prefix names the concrete class
        # because four strategies share this setup and their banners are otherwise
        # indistinguishable in one log.
        self._log_loss_objective(f"[{type(self).__name__}]")

        StrategyInitializationHelper.initialize_profiling_service(self, fallback_enabled=False)

        self.async_metrics_reporter = AsyncMetricsReporter(batch_size=10)
        self.optimization_metrics = OptimizationMetrics(name="gan_training")

        def metrics_callback(metrics: dict) -> None:
            """Async callback for reporting aggregated metrics."""
            # Use getattr to safely access logging_service
            logging_service = self.logging_service
            if logging_service is not None and logger.isEnabledFor(logging.DEBUG):
                for key, value in metrics.items():
                    logging_service.log_debug(
                        "Aggregated metric: %s=%.6f",
                        key,
                        value,
                        model_type=self.state.model_type,
                    )

        self.async_metrics_reporter.set_callback(metrics_callback)

        self._step_counter = 0

    def _check_discriminator_features(self: "BaseTrainingStrategy") -> bool:
        """Check if discriminator supports feature extraction."""
        try:
            disc_forward = self.discriminator_model.forward
            if disc_forward and hasattr(disc_forward, "__code__"):
                return "return_features" in disc_forward.__code__.co_varnames
        except (AttributeError, TypeError) as _exc:
            logger.debug("Suppressed exception: %s", _exc)
        return False

    def _should_apply_r1_regularization(
        self: "BaseTrainingStrategy", epoch: int | None, iteration: int = 0
    ) -> bool:
        """Determine if R1 regularization should be applied this step."""
        try:
            if self.config.losses and self.config.losses.gan:
                interval = self.config.losses.gan.r1_interval
            else:
                interval = 16
        except AttributeError:
            interval = 16

        if interval > 0:
            if iteration > 0:
                return (iteration % interval) == 0
            if epoch is not None:
                return (epoch % interval) == 0
            return False

        try:
            if (
                self.config.losses
                and self.config.losses.gan
                and hasattr(self.config.losses.gan, "r1_probability")
            ):
                probability = self.config.losses.gan.r1_probability
            else:
                probability = 1.0
        except AttributeError:
            probability = 1.0

        should_apply = torch.rand(()) < probability
        return should_apply

    def get_last_metrics(self) -> dict[str, Any]:
        """Return the detached component metrics, ON-DEVICE (#707).

        Values are already detached on-device at the store sites, so this is a plain copy.
        """
        return dict(getattr(self, "_last_step_metrics", {}))
