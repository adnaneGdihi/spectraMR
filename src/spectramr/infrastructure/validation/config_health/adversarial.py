"""Discriminator/GAN-loss pairing."""

from typing import Any  # noqa: I001
from collections.abc import Mapping
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class AdversarialHealthChecks:
    """Discriminator/GAN-loss pairing."""

    def check_discriminator_requires_gan_losses(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """F15 (2026-05-21 smoke audit): when the YAML declares a
        discriminator under ``model.discriminator_component``,
        ``losses.gan`` must also be present — otherwise ``_build_composite_gan`` doesn't build the
        discriminator optimizer and ``Trainer.execute_step`` crashes
        with ``step_configs[1] (name='discriminator') has optimizer=None``.

        This Tier-1 check catches the bug at audit time so the smoke
        wrapper's audit gate stops the experiment at submission, not
        runtime. See TODO/audit/smoke_audit_20260521.md §F11+§F15.
        """
        model = getattr(config, "model", None)
        if model is None:
            return HealthCheckResult(
                passed=True,
                check_name="discriminator_gan_losses",
                message="No model section.",
                severity="info",
            )
        has_discriminator = getattr(model, "discriminator_component", None) is not None
        losses = getattr(config, "losses", None)
        gan = getattr(losses, "gan", None) if losses is not None else None
        enable_adv = getattr(gan, "enable_adversarial", False) if gan is not None else False
        if not has_discriminator:
            if enable_adv:
                return self._adversarial_without_discriminator(model)
            return HealthCheckResult(
                passed=True,
                check_name="discriminator_gan_losses",
                message="No discriminator declared.",
                severity="info",
            )

        # When a discriminator is declared, ``losses.gan.enable_adversarial``
        # must be truthy. Otherwise the GAN composite isn't built.
        if enable_adv:
            return HealthCheckResult(
                passed=True,
                check_name="discriminator_gan_losses",
                message="Discriminator declared and losses.gan present.",
                severity="info",
            )

        return HealthCheckResult(
            passed=False,
            check_name="discriminator_gan_losses",
            message=(
                "Model declares a discriminator (via "
                "``model.discriminator_component``) but ``losses.gan`` is missing "
                "or ``enable_adversarial`` is false. The discriminator "
                "step would have ``optimizer=None`` at runtime and "
                "Trainer.execute_step would crash."
            ),
            severity="error",
            category="discriminator_gan_losses",
            yaml_keys=[
                "model.discriminator_component",
                "losses.gan.enable_adversarial",
            ],
            fix_hint=(
                "Add a ``losses.gan:`` block with at minimum "
                "``enable_adversarial: true`` (and ``lambda_adv``, "
                "``gan_loss_type``, ``disc_updates``). See "
                "src/config/schemas/loss.py GANLossesConfig for "
                "the full field set."
            ),
        )

    @staticmethod
    def _adversarial_without_discriminator(model: Any) -> HealthCheckResult:
        """The converse of the check above: an adversarial loss with no critic to train.

        ``training_mode: gan`` raises at build time; the disentangled strategies skip the
        adversarial step instead, so an arm trained without the GAN it declared.
        """
        model_kwargs = getattr(model, "model_kwargs", None) or {}
        nested = isinstance(model_kwargs, Mapping) and "discriminator_component" in model_kwargs
        cause = (
            "It is declared under model.model_kwargs.discriminator_component, which the "
            "model builder never reads. "
            if nested
            else ""
        )
        return HealthCheckResult(
            passed=False,
            check_name="discriminator_gan_losses",
            message=(
                "losses.gan.enable_adversarial is true but no discriminator is declared "
                f"under model.discriminator_component. {cause}No discriminator is built, "
                "so the adversarial term either crashes the build or never trains."
            ),
            severity="error",
            category="discriminator_gan_losses",
            yaml_keys=["model.discriminator_component", "losses.gan.enable_adversarial"],
            fix_hint=(
                "Declare model.discriminator_component (name + kwargs), or set "
                "losses.gan.enable_adversarial: false."
            ),
        )

    # ──────────────────────────────────────────────────────────────────── #
    # F4 / E20 — AdversarialMixin requires losses.gan at audit-time.
    #
    # The 2026-05-16 smoke audit found 35 runtime ValueError hits from
    # `AdversarialMixin.__init__` raising "AdversarialMixin requires
    # `config.losses.gan` to be set". Strategies whose class hierarchy
    # includes AdversarialMixin (training_mode in {gan, disentangled,
    # guided_sr}) need `losses.gan:` populated in the YAML. The previous
    # behavior pushed detection to strategy construction, after the
    # smoke wrapper had already invested seconds in dataloader / model
    # setup. Hoisting to audit-time per CLAUDE.md pitfall #10.
    # ──────────────────────────────────────────────────────────────────── #

    # Training modes whose resolved strategy class inherits from
    # AdversarialMixin. Sourced from
    # `src/infrastructure/training/strategy_factory.py` and confirmed by
    # `grep AdversarialMixin src/infrastructure/training/strategies/`.
    # Add new entries here when a new strategy mixes in AdversarialMixin.
    _ADVERSARIAL_TRAINING_MODES = frozenset({"gan", "disentangled", "guided_sr"})

    def check_adversarial_strategy_requires_gan_loss(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Strategies using ``AdversarialMixin`` must declare ``losses.gan``.

        Audit anchor: TODO/audit/smoke_audit_20260516.md §F4. The mixin
        raises at ``__init__`` time when ``config.losses.gan`` is None;
        promoting this to an audit-time error lets the smoke wrapper
        gate the run before it spins up the data loaders.
        """
        check_name = "adversarial_strategy_requires_gan_loss"
        training = getattr(config, "training", None)
        if training is None:
            return HealthCheckResult(
                True,
                check_name,
                "no training block",
                "info",
            )
        mode = self._paradigm(config)
        if mode not in self._ADVERSARIAL_TRAINING_MODES:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"training_mode={mode!r} does not use AdversarialMixin "
                    f"(checked set: {sorted(self._ADVERSARIAL_TRAINING_MODES)})."
                ),
                "info",
            )
        losses = getattr(config, "losses", None)
        gan = getattr(losses, "gan", None) if losses is not None else None
        if gan is None:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"training.training_mode={mode!r} resolves to a strategy "
                    "using AdversarialMixin, which requires "
                    "`config.losses.gan` to be populated. The runtime "
                    "raises ValueError('AdversarialMixin requires "
                    "`config.losses.gan` to be set') during strategy "
                    "construction."
                ),
                "error",
                category="strategy_requires_schema",
                yaml_keys=["training.strategy_class", "losses.gan"],
                fix_hint=(
                    "Add a `losses.gan:` block to the YAML with at least "
                    "`lambda_adv`, `disc_updates`, `r1_interval`, "
                    "`r1_probability`. The canonical example lives in "
                    "src/spectramr/config/schemas/templates/v1.0_reference.yaml."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"training_mode={mode!r}: losses.gan populated.",
            "info",
        )
