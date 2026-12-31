"""Cross-theme helpers (registries, strategy, paradigm, dotted attr)."""

from typing import Any, Literal

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import logger


def _arm_paradigm(config: Any) -> str:
    """The arm's paradigm, declared by its strategy class (``paradigm_of``).

    Empty when no strategy resolves: the audit's ``plan.strategy_resolves_to_declared``
    refutes that, so a paradigm-specific check is simply not applicable.
    """
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategy_factory import paradigm_of

    try:
        return paradigm_of(config).lower()
    except ConfigurationError:
        return ""


def strategy_class_tolerating(
    config: Any, *, tolerate: tuple[type[BaseException], ...]
) -> tuple[type | None, BaseException | None]:
    """The arm's strategy class, or the tolerated exception; anything else propagates.

    ``get_strategy_class`` is an instance method, not a classmethod. The import is at
    call time because tests patch the factory.
    """
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    try:
        return TrainingStrategyFactory().get_strategy_class(config), None
    except tolerate as exc:
        return None, exc


def model_registry(*, populate: Literal["if_empty", "always"]) -> dict[str, dict[str, Any]]:
    """MODEL_REGISTRY after the populate policy the caller names; import errors propagate.

    The imports are at call time because tests patch both names.
    """
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    if populate == "always" or not MODEL_REGISTRY:
        populate_model_registry()
    return MODEL_REGISTRY


class HealthCheckSupport:
    """Cross-theme helpers (registries, strategy, paradigm, dotted attr)."""

    def _lazy_load_registries(self) -> None:
        """Lazily load model/strategy/loss registries to avoid import cycles."""
        if self._model_registry is not None:
            return

        try:
            from spectramr.models.construction.lookup import generator_classes

            self._model_registry = set(generator_classes())
        except (ImportError, ModuleNotFoundError) as e:
            logger.warning("Model registry unavailable: %s", e)
            self._model_registry = set()

        try:
            # [FIX] Use TrainingStrategyFactory registry (single source of truth)
            from spectramr.infrastructure.training.strategy_factory import (
                TrainingStrategyFactory,
            )

            self._strategy_registry = set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.keys())
        except (ImportError, ModuleNotFoundError) as e:
            logger.warning("Strategy registry unavailable: %s", e)
            self._strategy_registry = set()
        except AttributeError as e:
            logger.warning("TrainingStrategyFactory missing CLASS_PATHS: %s", e)
            self._strategy_registry = set()

        try:
            # Importing the package triggers every @register_loss decorator.
            import spectramr.models.losses  # noqa: F401
            from spectramr.models.losses.registry import LossRegistry

            self._loss_registry = {n.lower() for n in LossRegistry.list_selectable()}
        except (ImportError, ModuleNotFoundError, AttributeError) as e:
            logger.warning("Loss registry unavailable: %s", e)
            self._loss_registry = set()

    @classmethod
    def _strategy_bridges_kspace_to_image(cls, config: Any) -> bool:
        """Does this arm's strategy hand its image-domain network ``A^H y``?

        ``ReconstructionTrainingStrategy._prepare_generator_inputs`` applies the
        adjoint exactly when ``needs_kspace_to_image_bridge`` says so; a strategy
        outside that family applies nothing, and the loader's domain is what the
        network reads.
        """
        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )

        strategy_cls = cls._resolve_strategy_class(config)
        return cls._strategy_feeds_measurement_adjoint(config) or (
            strategy_cls is not None
            and issubclass(strategy_cls, ReconstructionTrainingStrategy)
            and needs_kspace_to_image_bridge(config)
        )

    @classmethod
    def _strategy_feeds_measurement_adjoint(cls, config: Any) -> bool:
        """Does the strategy class declare that it forms ``A^H y`` from the batch itself?"""
        strategy_cls = cls._resolve_strategy_class(config)
        return strategy_cls is not None and strategy_cls.feeds_measurement_adjoint

    @classmethod
    def _strategy_fft_bridges_kspace_losses(cls, config: Any) -> bool:
        """Does the arm's strategy fft2c an IMAGE prediction before its k-space losses?"""
        if not getattr(cls._resolve_strategy_class(config), "fft_bridges_kspace_losses", False):
            return False
        from spectramr.infrastructure.training.utils.domain_inference import (
            infer_output_domain,
        )

        try:
            return infer_output_domain(config) == "image"
        except Exception:  # an inconsistent domain is the domain checks' finding
            return False

    @classmethod
    def _bridged_entries(cls, config: Any, entries: Any) -> list[Any]:
        """The enabled ones of ``entries`` that LossBuilder applies to the prediction.

        A loss the strategy requires reads tensors of the strategy's own forward, so neither the
        builder's bridges nor ``losses.output_domain`` say anything about it.
        """
        from spectramr.infrastructure.training.strategies.required_losses import required_losses_for
        from spectramr.models.losses.weights import canonical_loss_name

        strategy_cls = cls._resolve_strategy_class(config)
        own = {} if strategy_cls is None else required_losses_for(strategy_cls, config)
        return [
            entry
            for entry in entries or []
            if getattr(entry, "enabled", True)
            and canonical_loss_name(getattr(entry, "name", "<unknown>")) not in own
        ]

    @staticmethod
    def _resolve_strategy_class(config: Any) -> type | None:
        """The arm's strategy class, or ``None`` when it does not resolve.

        Unresolvable strategies are reported by the strategy-registry check; here
        ``None`` only withholds the strategy-dependent adjustment.
        """
        # A failure is refuted by the plan's strategy_resolves_to_declared.
        strategy_cls, _ = strategy_class_tolerating(config, tolerate=(Exception,))
        return strategy_cls if isinstance(strategy_cls, type) else None

    # ------------------------------------------------------------------
    # Tier-1 warnings-and-fallbacks additions (audit-ladder extension):
    # - check_early_stopping_metric_compatibility
    # - check_metric_channel_compatibility
    # - check_paradigm_required_fields
    # ------------------------------------------------------------------

    @staticmethod
    def _attr_path_get(config: TrainingSettings, path: tuple[str, ...]) -> Any:
        node: Any = config
        for key in path:
            if node is None:
                return None
            node = getattr(node, key, None)
            if node is None:
                return None
        return node

    # ----------------------------------------------------------------
    # PMPS Phase-1/2/3/4 — paradigm-specific Tier-1 checks.
    # ----------------------------------------------------------------
    def _paradigm(self, config: TrainingSettings) -> str:
        return _arm_paradigm(config)

    # ----------------------------------------------------------------
    # Phase-2 (IB-VF / InfoNCE) — Tier-1 checks.
    # ----------------------------------------------------------------
    @staticmethod
    def _typed_training_block(config: TrainingSettings, attr: str, model_cls: type):
        """Fetch ``training.<attr>``, coercing a raw dict to its typed schema.

        ``ib_vf`` / ``twin_dps`` are accepted as extra dicts by
        :class:`TrainingStrategyConfigSchema` (they are ``Any``-typed to
        avoid an import cycle, like ``tto``), so callers may receive a plain
        ``dict``. Coercing it here lets the downstream checks read real
        values and prevents ``'dict' object has no attribute ...`` crashes
        (audit-2026-05-21).
        """
        block = getattr(getattr(config, "training", None), attr, None)
        if isinstance(block, dict):
            try:
                block = model_cls(**block)
            except Exception:
                return block  # individual checks fall back to getattr defaults
        return block

    @staticmethod
    def _is_equivariant_imaging_arm(config: "TrainingSettings") -> bool:
        """True iff the arm selects EquivariantImagingStrategy (block or key)."""
        training = getattr(config, "training", None)
        if getattr(training, "equivariant_imaging", None) is not None:
            return True
        strategy_class = str(getattr(training, "strategy_class", "") or "")
        if strategy_class.endswith("equivariant_imaging_strategy.EquivariantImagingStrategy"):
            return True
        training_mode = _arm_paradigm(config)
        return training_mode in {"equivariant_imaging", "robust_ei"}
