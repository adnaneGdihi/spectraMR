"""Conditioning sources, contrast threading."""

from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class ConditioningHealthChecks:
    """Conditioning sources, contrast threading."""

    @staticmethod
    def _conditioning_source_error(
        sources: list[str],
        registered: set[str],
        supported: set[str] | None,
    ) -> str | None:
        """Pure decision logic for the conditioning guard (testable alone).

        ``supported is None`` ⇒ the strategy class could not be resolved, so
        only the registered-source check runs. An empty ``supported`` set ⇒ the
        resolved strategy consumes no conditioning (silent no-op).
        """
        unknown = [s for s in sources if s not in registered]
        if unknown:
            return (
                f"unknown conditioning source(s) {unknown}; registered encoders: "
                f"{sorted(registered)}. Register one via @register_conditioner or "
                "remove the source."
            )
        if supported is not None:
            if not supported:
                return (
                    "model.conditioning.enabled but the training strategy consumes "
                    "no conditioning (_SUPPORTED_CONDITION_SOURCES is empty) — "
                    "enabling it here is a silent no-op (CLAUDE.md #9). Wire the "
                    "strategy to consume the context, or disable conditioning."
                )
            missing = [s for s in sources if s not in supported]
            if missing:
                return (
                    f"the training strategy does not consume conditioning source(s) "
                    f"{missing}; it supports {sorted(supported)}. Those sources would "
                    "be silently ignored at runtime."
                )
        return None

    def check_conditioning_sources_supported(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1: ``model.conditioning`` sources must be registered AND consumed.

        Guards the silent-no-op surface: a YAML that enables conditioning on a
        strategy which never populates the context, or names an unregistered
        source, fails at audit time instead of being ignored at runtime.
        """
        cond = getattr(getattr(config, "model", None), "conditioning", None)
        if cond is None or not getattr(cond, "enabled", False):
            return HealthCheckResult(
                passed=True,
                check_name="conditioning_sources_supported",
                message="model.conditioning disabled — skipped.",
                severity="info",
            )
        sources = list(getattr(cond, "sources", []) or [])
        from spectramr.models.conditioning.encoders import _CONDITIONER_REGISTRY

        registered = set(_CONDITIONER_REGISTRY)
        from spectramr.domain.exceptions import ConfigurationError

        supported: set[str] | None
        strat_cls, unresolved = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if unresolved is not None:
            supported = None  # unresolved — only source-validity is enforced
        else:
            supported = set(getattr(strat_cls, "_SUPPORTED_CONDITION_SOURCES", ()) or ())

        err = self._conditioning_source_error(sources, registered, supported)
        if err:
            return HealthCheckResult(
                passed=False,
                check_name="conditioning_sources_supported",
                message=err,
                severity="error",
                category="conditioning",
                yaml_keys=["model.conditioning.sources"],
            )
        return HealthCheckResult(
            passed=True,
            check_name="conditioning_sources_supported",
            message=(
                f"conditioning sources {sources} are registered and supported by "
                "the strategy (runtime propagation enforced by the mechanism-fires "
                "guard in ConditioningMixin._apply_input_conditioning)."
            ),
            severity="info",
        )

    @staticmethod
    def _model_kwarg(config: Any, key: str, default: Any = None) -> Any:
        """Read ``model.model_kwargs[key]`` tolerating dict- or object-form kwargs."""
        model = getattr(config, "model", None)
        mk = getattr(model, "model_kwargs", None) if model is not None else None
        if mk is None:
            return default
        if isinstance(mk, dict):
            return mk.get(key, default)
        return getattr(mk, key, default)

    def check_contrast_conditioning_strategy_threaded(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """A contrast-widened model requires a strategy that threads ``contrast_id``.

        Anchor: MRIxFields2026 multicontrast rollout, 2026-07-07. The dataset
        always emits ``batch['contrast_id']``; a model widened with
        ``model_kwargs.use_contrast_conditioning: true`` guards on that key
        (#15 — no silent mode-averaging) and RAISES "batch carries no
        'contrast_id'" at step 0 if its ``training.strategy_class`` drops the key
        before the model forward. The allow-list of threaded strategies is the
        SSOT in ``config.validation_constants.CONTRAST_THREADED_STRATEGIES``; this
        moves that step-0 crash to Tier-1 pre-flight.
        """
        enabled = self._model_kwarg(config, "use_contrast_conditioning", False)
        if not enabled:
            return HealthCheckResult(
                passed=True,
                check_name="contrast_conditioning_strategy_threaded",
                message="use_contrast_conditioning off; skipping.",
                severity="info",
            )
        training = getattr(config, "training", None)
        strat = getattr(training, "strategy_class", None) if training else None
        try:
            from spectramr.config.validation_constants import (
                CONTRAST_THREADED_STRATEGIES,
            )
        except Exception as exc:  # pragma: no cover - import safety
            return HealthCheckResult(
                passed=True,
                check_name="contrast_conditioning_strategy_threaded",
                message=f"validation_constants unavailable; skipping ({exc}).",
                severity="info",
            )
        if strat in CONTRAST_THREADED_STRATEGIES:
            return HealthCheckResult(
                passed=True,
                check_name="contrast_conditioning_strategy_threaded",
                message=f"strategy_class={strat!r} threads contrast_id.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="contrast_conditioning_strategy_threaded",
            message=(
                f"model_kwargs.use_contrast_conditioning=True but "
                f"training.strategy_class={strat!r} does NOT thread contrast_id to "
                f"the model forward. The widened model's #15 guard will raise "
                f"'batch carries no contrast_id' at step 0."
            ),
            severity="error",
            category="silent_fallback",
            yaml_keys=[
                "model.model_kwargs.use_contrast_conditioning",
                "training.strategy_class",
            ],
            fix_hint=(
                "Thread contrast_id through this strategy (mirror "
                "field_flow_strategy: pass contrast_id=batch.get('contrast_id') to "
                "the model in both training and validation) and add it to "
                "CONTRAST_THREADED_STRATEGIES, or set use_contrast_conditioning: "
                f"false. Threaded strategies: {sorted(CONTRAST_THREADED_STRATEGIES)}."
            ),
        )
