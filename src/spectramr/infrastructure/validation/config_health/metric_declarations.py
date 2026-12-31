"""Metric names registered, b0 Hz metric."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class MetricDeclarationHealthChecks:
    """Metric names registered, b0 Hz metric."""

    def check_metric_names_are_registered(self, config: TrainingSettings) -> HealthCheckResult:
        """Every declared metric name must resolve in ``MetricsRegistry``.

        This is what makes the list safe to prefer over the 86 ``compute_*``
        flags. A flag could name a metric that does not exist and simply do
        nothing -- **21** of them do, and ``compute_advanced_metrics`` defaults
        to ``True`` while **734** arms set it explicitly and NOTHING reads it.
        (Both figures were stale here -- 17 and 249 -- until re-measured
        2026-08-02; CLAUDE.md carries the reproducer, pinned by
        ``tests/unit/core/metrics/test_flag_map.py``.) With a list, registry
        membership is the validator, so the same
        mistake is a startup error instead of a silently-missing measurement
        (pitfall #18: the arm grades on a metric the run never computes).

        Skips when both lists are empty, i.e. for every arm still on the flags.

        **Two surfaces, not one.** ``metrics.compute`` configures the TRAINING
        metrics computer; ``validation.scoring.compute`` configures the
        VALIDATION one (``mixins/metrics_mixin.py`` prefers it when non-empty),
        and they are routinely different lists on the same arm. This check read
        only the first until 2026-09-16, so a typo on the surface that grades an
        arm's headline numbers was not an error -- it was a column that never
        appeared. That is the same shape as #2116, one layer up: the name is
        accepted, nothing computes it, and the run reports success.

        **The surfaces follow different rules.** ``metrics.compute`` must be
        registered. ``validation.scoring.compute`` may also name a key the
        strategy writes itself (``val_loss`` when its validation path writes it,
        or a name in the strategy's ``capabilities.emitted_metrics``). That rule belongs to
        :func:`spectramr.core.metrics.validation_names.partition_validation_compute`,
        the predicate the runtime applies, so the audit cannot reject a name the
        run produces (#2819). The audit is stricter in one respect: it errors on
        an unowned name even when the strategy has declared no emitted set.
        """
        metrics_compute = getattr(getattr(config, "metrics", None), "compute", None) or []
        scoring = getattr(getattr(config, "validation", None), "scoring", None)
        scoring_compute = getattr(scoring, "compute", None) or []
        declared = [*metrics_compute, *scoring_compute]
        if not declared:
            return HealthCheckResult(
                passed=True,
                check_name="metric_names_are_registered",
                message=(
                    "metrics.compute / validation.scoring.compute not used; "
                    "arm is on the compute_* flags."
                ),
                severity="info",
            )
        try:
            from spectramr.core.metrics import MetricsRegistry
        except Exception as e:
            return HealthCheckResult(
                passed=True,
                check_name="metric_names_are_registered",
                message=f"MetricsRegistry not importable; skipping ({e}).",
                severity="info",
            )
        from spectramr.core.metrics.former_names import RETIRED_METRIC_NAMES
        from spectramr.core.metrics.validation_names import partition_validation_compute
        from spectramr.infrastructure.validation.witness.checks.validation_metric_checks import (
            validation_owners_for,
        )

        def retired_hint(n: str) -> str:
            c = RETIRED_METRIC_NAMES.get(n.lower())
            return f" (retired spelling; use {c!r})" if c else ""

        #: ``(surface, name)`` so the error names the key the reader has to edit.
        unknown = [
            ("metrics.compute", n) for n in metrics_compute if not MetricsRegistry.is_registered(n)
        ]
        restricted = [n for n in declared if MetricsRegistry.is_strategy_only(n)]
        if restricted:
            return HealthCheckResult(
                passed=False,
                check_name="metric_names_are_registered",
                message=f"strategy-only metric(s) cannot be declared in a config: {restricted}.",
                severity="error",
                category="metrics_misconfiguration",
                yaml_keys=["metrics.compute", "validation.scoring.compute"],
                fix_hint="Remove them; the strategy that owns each one reports it itself.",
            )
        strategy_name = None
        if scoring_compute:
            emitted, universal, strategy_name = validation_owners_for(config)
            _, unowned = partition_validation_compute(
                scoring_compute, emitted, MetricsRegistry.is_registered, universal=universal
            )
            unknown += [("validation.scoring.compute", n) for n in unowned]
        if not unknown:
            surfaces = [
                s_
                for s_, names in (
                    ("metrics.compute", metrics_compute),
                    ("validation.scoring.compute", scoring_compute),
                )
                if names
            ]
            return HealthCheckResult(
                passed=True,
                check_name="metric_names_are_registered",
                message=(
                    f"all {len(declared)} declared metric(s) are registered or emitted "
                    f"({', '.join(surfaces)})."
                ),
                severity="info",
            )
        offending = sorted({s_ for s_, _ in unknown})
        owner = (
            f"; for validation.scoring.compute, nor emitted by {strategy_name}'s validation path"
            if strategy_name is not None
            else ""
        )
        return HealthCheckResult(
            passed=False,
            check_name="metric_names_are_registered",
            message=(
                f"{len(unknown)} unregistered metric(s){owner}: "
                f"{[f'{s_}: {n}' + retired_hint(n) for s_, n in unknown]}. The run would "
                "report success while never computing them."
            ),
            severity="error",
            category="metrics_misconfiguration",
            yaml_keys=offending,
            fix_hint=(
                "Use a registered canonical name; "
                "`MetricsRegistry.list_available()` enumerates them. On "
                "validation.scoring.compute, a key the strategy's validation_step writes "
                "is legal once it is declared in capabilities.emitted_metrics."
            ),
        )

    def check_b0_field_metric_requires_hz_model(
        self, config: "TrainingSettings"
    ) -> HealthCheckResult:
        """The static half of the b0_field_rmse units lock (pitfall #16).

        ``b0_field_rmse`` is an *absolute Hz* metric: grading anything that is
        not an Hz field against a real B0 is the bssfp_peak_finder facade (it
        returns a corrected image, not a field). So if the config requests
        ``b0_field_rmse`` (or its ``b0_rmse_hz`` alias), the chosen model MUST
        declare ``output_field_units == "Hz"``. The runtime guard
        (``field_comparability``) is the second lock; together they make the
        Hz-vs-Hz invariant un-bypassable by a later config edit.
        """
        check_name = "b0_field_metric_requires_hz_model"
        validation = getattr(config, "validation", None)
        metrics = (validation.scoring.compute if validation else None) or []
        requested = {m.lower() for m in metrics if isinstance(m, str)}
        if not (requested & {"b0_field_rmse", "b0_rmse_hz"}):
            return HealthCheckResult(
                True,
                check_name,
                "b0_field_rmse not requested — units lock not applicable.",
                "info",
            )
        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None)
        units = None
        try:
            from spectramr.models.registry import get_model_capabilities

            caps = get_model_capabilities(model_type) if model_type else None
            units = getattr(caps, "output_field_units", None) if caps else None
        except Exception:  # registry miss must not crash the audit
            units = None
        if units == "Hz":
            return HealthCheckResult(
                True,
                check_name,
                f"model {model_type!r} declares output_field_units='Hz' for b0_field_rmse.",
                "info",
                category="b0_field_metric_units",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"validation.metrics requests 'b0_field_rmse' (an absolute Hz "
                f"metric) but model {model_type!r} does not declare "
                f"output_field_units='Hz' (got {units!r}). Grading a non-Hz / "
                f"image output as a B0 field is the bssfp_peak_finder facade "
                f"(pitfall #16)."
            ),
            "error",
            category="b0_field_metric_units",
            yaml_keys=["validation.metrics", "model.model_type"],
            fix_hint=(
                "Use a model that declares output_field_units='Hz' (e.g. "
                "bssfp_b0_regressor), or drop b0_field_rmse from validation.scoring."
            ),
        )
