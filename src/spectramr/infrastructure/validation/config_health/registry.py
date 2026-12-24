"""Required sections, model/transform registries."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import model_registry


class RegistryHealthChecks:
    """Required sections, model/transform registries."""

    # Required top-level config sections (actual TrainingSettings fields)
    REQUIRED_SECTIONS = ["data", "model", "training", "optimization", "logging"]  # noqa: RUF012

    def check_required_sections(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Check that required configuration sections are present."""
        results = []

        for section in self.REQUIRED_SECTIONS:
            has_section = hasattr(config, section) and getattr(config, section) is not None
            results.append(
                HealthCheckResult(
                    passed=has_section,
                    check_name="required_section",
                    message=f"Section '{section}' {'present' if has_section else 'MISSING'}",
                    severity="error" if not has_section else "info",
                )
            )

        return results

    def check_model_registry(self, config: TrainingSettings) -> HealthCheckResult:
        """Verify model_type exists in registry."""
        self._lazy_load_registries()

        model_type = config.model.model_type
        if model_type is None:
            return HealthCheckResult(
                passed=False,
                check_name="model_registry",
                message="model.model_type not specified",
                severity="error",
            )

        # An empty registry means the check could not run — it does NOT mean the
        # model is fine. Reporting it as passed/info turned the audit's single
        # model-existence gate into a no-op whenever the import broke, so a
        # typo'd model_type sailed through pre-flight and failed at build time
        # instead (non-negotiable 3: absent is a state to report, never a state
        # to infer). ``_lazy_load_registries`` only empties the set on an
        # ImportError/AttributeError, both already logged, so this fires on a
        # genuine import regression and nothing else — measured on this host:
        # 332 model names / 206 strategy keys load.
        if not self._model_registry:
            return HealthCheckResult(
                passed=False,
                check_name="model_registry",
                message=(
                    f"model registry unavailable — cannot validate "
                    f"model_type='{model_type}'. This is an import regression in "
                    "ModelFactory, not a property of the config; see the "
                    "'Model registry unavailable' warning logged above."
                ),
                severity="error",
            )

        in_registry = model_type in self._model_registry
        return HealthCheckResult(
            passed=in_registry,
            check_name="model_registry",
            message=f"model_type='{model_type}' {'registered' if in_registry else 'NOT FOUND in registry'}",
            severity="error" if not in_registry else "info",
        )

    def check_registered_model_resolves(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1: a registered model_type must resolve to a *concrete* class.

        ``check_model_registry`` already verifies membership. This adds the
        regression guard for the Category-C re-introduction failure mode
        (TODO/deleted_model_types_reimplementation_plan.md Phase 0): an
        advertised name that maps to an abstract base class, ``None``, or a
        class without a ``forward`` would pass Tier-0 yet ``KeyError`` / raise
        ``TypeError`` at ``model_factory.build()``. We inspect the decorator
        registry (``MODEL_REGISTRY``) because it carries the class objects;
        names that exist only in the wider ModelFactory set are skipped here
        (they are covered by ``check_model_registry``).
        """
        import inspect

        model_type = config.model.model_type
        if not model_type:
            return HealthCheckResult(
                passed=True,
                check_name="registered_model_resolves",
                message="no model_type to resolve",
                severity="info",
            )
        try:
            MODEL_REGISTRY = model_registry(populate="if_empty")  # noqa: N806
        except Exception as e:
            # Same posture as check_model_registry above: a registry that will
            # not import is a failure of the checker's precondition, and a
            # silently-skipped Tier-1 resolve check is indistinguishable from a
            # resolve check that passed.
            return HealthCheckResult(
                passed=False,
                check_name="registered_model_resolves",
                message=(
                    f"model registry unavailable ({e}); the resolve-check could "
                    "NOT run — this is an import regression, not a clean config"
                ),
                severity="error",
            )

        entry = MODEL_REGISTRY.get(model_type)
        if entry is None:
            # Not in the decorator registry; membership is enforced by
            # check_model_registry against the wider factory set.
            return HealthCheckResult(
                passed=True,
                check_name="registered_model_resolves",
                message=f"model_type='{model_type}' not in decorator registry (deferred to model_registry check)",
                severity="info",
            )

        cls = entry.get("class")
        problems: list[str] = []
        if cls is None:
            problems.append("registry entry has no class object")
        else:
            if inspect.isabstract(cls):
                problems.append(
                    f"{cls.__qualname__} is abstract "
                    f"({sorted(getattr(cls, '__abstractmethods__', ()))})"
                )
            if not callable(getattr(cls, "forward", None)):
                problems.append(f"{cls.__qualname__} has no callable forward()")

        if problems:
            return HealthCheckResult(
                passed=False,
                check_name="registered_model_resolves",
                message=(
                    f"model_type='{model_type}' resolves to a non-buildable class: "
                    + "; ".join(problems)
                ),
                severity="error",
                yaml_keys=["model.model_type"],
                category="registered_model_resolves",
                fix_hint=(
                    "Register a concrete nn.Module (with forward) under this "
                    "name, or remove the name from VALID_MODEL_TYPES."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="registered_model_resolves",
            message=f"model_type='{model_type}' → concrete buildable class",
            severity="info",
        )

    def check_transform_names_are_registered(self, config: TrainingSettings) -> HealthCheckResult:
        """Every ``data.processing.transforms`` name must resolve in the registry.

        Same shape as :meth:`check_metric_names_are_registered`, and for the
        same reason. ``data.processing.transforms`` was typed
        ``list[dict[str, Any]]`` with no validator, and its only consumer
        matched the single literal ``"graph_encoding"`` and stopped -- so every
        other declaration validated at load and was then silently discarded.
        Committed arms named for ``slice_profile``, ``synthetic_lesion`` and
        ``scout_acquisition`` trained without the mechanism they are named for,
        and the four arms spelling a dotted import path never had a resolver at
        all. Registry membership makes that a Tier-1 error instead of a
        silently-missing transform (pitfall #16 behind pitfall #15).

        Skips when the list is empty, i.e. for almost every arm.
        """
        declared = getattr(
            getattr(getattr(config, "data", None), "processing", None),
            "transforms",
            None,
        )
        if not declared:
            return HealthCheckResult(
                passed=True,
                check_name="transform_names_are_registered",
                message="data.processing.transforms not used.",
                severity="info",
            )
        try:
            from spectramr.data.chain.registry import list_transforms
        except Exception as e:
            return HealthCheckResult(
                passed=True,
                check_name="transform_names_are_registered",
                message=f"transform registry not importable; skipping ({e}).",
                severity="info",
            )
        known = set(list_transforms())
        unknown: list[str] = []
        unnamed = 0
        for entry in declared:
            name = entry.get("name") if isinstance(entry, dict) else getattr(entry, "name", None)
            if not name:
                unnamed += 1
            elif name not in known:
                unknown.append(str(name))
        if not unknown and not unnamed:
            return HealthCheckResult(
                passed=True,
                check_name="transform_names_are_registered",
                message=f"all {len(declared)} declared transform(s) are registered.",
                severity="info",
            )
        parts = []
        if unknown:
            parts.append(f"{len(unknown)} unregistered name(s): {unknown}")
        if unnamed:
            parts.append(f"{unnamed} entry/entries with no 'name' key")
        return HealthCheckResult(
            passed=False,
            check_name="transform_names_are_registered",
            message=(
                f"data.processing.transforms has {'; '.join(parts)}. "
                f"Registered: {sorted(known)}. Such an entry used to be "
                "silently discarded, so the run reported success without the "
                "transform. Dotted import paths are not supported."
            ),
            severity="error",
        )
