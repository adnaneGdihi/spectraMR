"""Construction-time refusals of declarations a strategy cannot honour; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations


def _refuse_unconsumed_data_consistency(self) -> None:
    """Refuse ``physics.data_consistency.enabled: true`` when nothing in this run applies it."""
    physics = self.config.physics
    dc = physics.data_consistency if physics is not None else None
    # ``is True``: a declared flag, never a truthy test double.
    if getattr(dc, "enabled", False) is not True:
        return
    from spectramr.core.module_utils import unwrap_model
    from spectramr.infrastructure.training.strategy_helpers import (
        StrategyInitializationHelper,
    )

    try:
        generator = self.env.generator
    except (AttributeError, KeyError):  # an environment that carries no generator yet
        return
    StrategyInitializationHelper.refuse_unconsumed_data_consistency(self, unwrap_model(generator))


def _refuse_unapplied_r1(self) -> None:
    """Refuse an R1 request (``enable_r1`` or a list entry) this strategy never applies."""
    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.models.losses.build_set import r1_request_sources

    losses = getattr(self.config, "losses", None)
    owner = next((k for k in type(self).__mro__ if "train_step" in k.__dict__), type(self))
    # A real schema only: a config double declares nothing.
    if owner.__dict__.get("applies_r1") or not isinstance(losses, LossConfigSchema):
        return
    sources = r1_request_sources(losses)
    if sources:
        raise ConfigurationError(
            f"{type(self).__name__} never applies R1 regularisation, but the config "
            f"requests it at {', '.join(sources)}. Remove the request: training would "
            "run without the penalty."
        )


def _refuse_unread_critic_knobs(self) -> None:
    """Refuse a non-default critic-loss knob on a strategy whose critic step ignores it."""
    from spectramr.config.schemas.loss import GANLossesConfig, LossConfigSchema
    from spectramr.domain.exceptions import ConfigurationError

    losses = getattr(self.config, "losses", None)
    gan = losses.gan if isinstance(losses, LossConfigSchema) else None
    owner = next((k for k in type(self).__mro__ if "train_step" in k.__dict__), type(self))
    if gan is None or owner.__dict__.get("reads_critic_loss_knobs"):
        return
    unread = [
        name
        for name in ("scale_critic_loss_by_lambda_adv", "r1_lazy_scaling")
        if getattr(gan, name) != GANLossesConfig.model_fields[name].default
    ]
    if unread:
        raise ConfigurationError(
            f"{type(self).__name__} does not read losses.gan.{'/'.join(unread)}: its "
            "critic step, if any, weights its own loss. Remove the setting."
        )


def _refuse_undeliverable_held_out(self) -> None:
    """Refuse declared held-out levels this strategy has no operator to produce."""
    from spectramr.config.schemas.validation import ValidationGatesConfigSchema
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    validation = self.config.validation
    gates = validation.gates if validation is not None else None
    # A real schema only: a config double declares nothing.
    if not isinstance(gates, ValidationGatesConfigSchema):
        return
    reason = held_out_blocker(type(self), self.config)
    if reason is not None:
        raise ConfigurationError(
            f"{type(self).__name__}: {reason}. Remove the grid or move the arm onto a "
            "strategy that serves it."
        )
