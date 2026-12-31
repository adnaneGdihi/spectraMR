"""Noise covariance + context routing (+ #4209 cohort_metric_refusal)."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating


class MetricRoutingHealthChecks:
    """Noise covariance + context routing (+ #4209 cohort_metric_refusal)."""

    def check_noise_covariance_supplied(self, config: TrainingSettings) -> HealthCheckResult:
        """A declared metric needing ``noise_cov`` only on an arm that supplies one (fatal).

        A name ``context_metrics_routed`` already reports as unrouted (it reads
        ``validation.scoring.compute``) is left to that check, so one fault is one finding.
        """
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
            scoring_compute_names,
        )
        from spectramr.infrastructure.training.strategies.mixins.validation_noise import (
            metrics_needing_noise_cov,
            noise_covariance_refusal,
        )
        from spectramr.infrastructure.validation.context_metric_routing import (
            configured_metric_names,
            unrouted_context_metrics,
        )

        check_name = "noise_covariance_supplied"
        metrics_compute = getattr(getattr(config, "metrics", None), "compute", None) or []
        scoring = getattr(getattr(config, "validation", None), "scoring", None)
        scored = scoring_compute_names(getattr(scoring, "compute", None)) or []
        wanted = metrics_needing_noise_cov([*metrics_compute, *scored])
        refusal = None
        if wanted:
            strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
            if error is not None:
                refusal = f"the strategy does not resolve ({error})."
            if strategy_cls is not None:
                reported = set(configured_metric_names(config))
                unrouted = [
                    n for n in unrouted_context_metrics(strategy_cls, wanted) if n not in reported
                ]
                if unrouted:
                    refusal = f"{strategy_cls.__name__} never hands {unrouted} their context."
                elif not unrouted_context_metrics(strategy_cls, wanted):
                    refusal = noise_covariance_refusal(config, strategy_cls)
        if refusal is None:
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message=(
                    f"{list(wanted)} receive the arm's noise covariance (or are reported "
                    "unrouted by context_metrics_routed)."
                    if wanted
                    else "no declared metric needs a noise covariance."
                ),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name=check_name,
            message=(
                f"{list(wanted)} need MetricContext.noise_cov and this arm supplies none: {refusal}"
            ),
            severity="error",
            yaml_keys=["metrics.compute", "validation.scoring.compute"],
            fix_hint=(
                "Declare data.r2r_covariance_source (target_mode: r2r) or "
                "physics.data_consistency.noise_sigma_source (committed on M4Raw, whitened "
                "with data.coils.whitening.enabled), not two that disagree; or drop the metric."
            ),
        )

    def check_cohort_metric_refusal(self, config: TrainingSettings) -> HealthCheckResult:
        """A k-space filling arm may not declare a metric its cohort retired.

        ``cohort_metric_refusal`` is the one predicate: the metrics computers raise on it and
        the audit's ``metrics_compute_is_scored_at_validation`` reads it. This result puts the
        refusal in ``train``'s pre-flight report, where ``context_metrics_routed`` used to
        absorb it. Fatal by owner decision (2026-11-23): the run cannot pass its first step.
        """
        from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
            cohort_metric_refusal,
        )

        refusal = cohort_metric_refusal(config)
        if refusal is None:
            return HealthCheckResult(True, "cohort_metric_refusal", "no retired metric.", "info")
        return HealthCheckResult(
            False,
            "cohort_metric_refusal",
            refusal,
            "error",
            yaml_keys=["metrics.compute", "validation.scoring.compute"],
        )

    def check_context_metrics_routed(self, config: TrainingSettings) -> HealthCheckResult:
        """A configured metric that needs context must be on a strategy that supplies it.

        ``sense_psnr``, ``rep_variance`` and the other context metrics raise without their
        maps / measurement. Only the shared validation path and diffusion's trust
        functionals build that context (#2703); on any other strategy the metric raises in
        the validation step, and ``gan.py`` swallows it into a warning that drops every
        validation metric of the run. Fatal (``FATAL_HEALTH_CHECKS``): ``train`` refuses it.
        """
        check_name = "context_metrics_routed"
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
            scoring_compute_names,
            validation_metric_set,
        )
        from spectramr.infrastructure.validation.context_metric_routing import (
            configured_output_transform,
            missing_context_fields,
            scores_output_transform,
            shared_path_missing_fields,
            unrouted_context_metrics,
            unrouted_output_transform,
        )
        from spectramr.infrastructure.validation.twin_metric_context import unserved_by_twin

        strategy_cls, error = strategy_class_tolerating(config, tolerate=(ConfigurationError,))
        if error is not None:
            return HealthCheckResult(
                True, check_name, f"strategy unresolved ({error}); n/a.", "info"
            )
        # The set validation actually scores: scoring.compute, else metrics.compute / compute_*.
        try:
            scored = validation_metric_set(config, strategy_cls)
            names, from_scoring = scored.registry, scored.source == "validation.scoring.compute"
        except (TypeError, ValueError):
            # An unowned or repeated name is the name checks' finding, and a cohort-retired
            # one is cohort_metric_refusal's; route the declared names regardless.
            scoring = getattr(getattr(config, "validation", None), "scoring", None)
            declared = scoring_compute_names(getattr(scoring, "compute", None))
            from_scoring = declared is not None
            metrics_compute = getattr(getattr(config, "metrics", None), "compute", None)
            names = declared if from_scoring else list(metrics_compute or [])
        unrouted = sorted(unrouted_context_metrics(strategy_cls, names))
        unserved = unserved_by_twin(config, strategy_cls, [n for n in names if n not in unrouted])
        transform = unrouted_output_transform(strategy_cls, configured_output_transform(config))
        if not unrouted and not unserved and transform is None:
            return HealthCheckResult(True, check_name, "no unrouted context metric.", "info")
        from spectramr.core.metrics.registry import MetricsRegistry

        source = (
            "validation.scoring.compute"
            if from_scoring
            else "metrics.compute (or the compute_* flag selecting it)"
        )
        if unserved and not unrouted and transform is None:
            listed = "; ".join(f"{name} (missing {why})" for name, why in sorted(unserved.items()))
            return HealthCheckResult(
                False,
                check_name,
                f"the items of data.scanner_twin (item: {config.data.scanner_twin.item}) do not "
                f"serve what the metric(s) {listed} from {source} need; refused before training.",
                "error",
                category="metric_context_unrouted",
                yaml_keys=[source.split(" ")[0], "data.scanner_twin.item"],
                fix_hint=f"Remove {', '.join(sorted(unserved))} from the arm.",
            )
        named, routes = [], []
        for name in unrouted:
            needs = ", ".join(sorted(MetricsRegistry.needs(name))) or "a context"
            missing = ", ".join(missing_context_fields(strategy_cls, name)) or needs
            named.append(f"{name} (needs {needs}; missing {missing})")
            beyond = shared_path_missing_fields(name)
            routes.append(
                f"{name}: no strategy on the shared validation path supplies {', '.join(beyond)}, "
                f"so only one whose routes_context_metric accepts {name!r} can score it"
                if beyond
                else f"{name}: any strategy on the shared validation path (e.g. reconstruction)"
            )
        needs_text = [f"metric(s) {'; '.join(named)} from {source}"] if unrouted else []
        keys = [source.split(" ")[0]] if unrouted else []
        if transform is not None:
            inert = not scores_output_transform(strategy_cls)
            needs_text.append(
                f"output_transform {transform!r} (never applied: this strategy scores its own "
                "validation without the metric-transform dispatcher)"
                if inert
                else f"output_transform {transform!r}"
            )
            keys.append("validation.scoring.output_transform")
            routes.append(f"{transform}: any strategy on the shared validation path")
        dropped = [*unrouted, *([transform] if transform else [])]
        return HealthCheckResult(
            False,
            check_name,
            f"{strategy_cls.__name__} never supplies the context that {' and '.join(needs_text)} "
            "need, so the run would train without producing them; refused before training.",
            "error",
            category="metric_context_unrouted",
            yaml_keys=[*keys, "training.strategy_class"],
            fix_hint=(
                f"Either remove {', '.join(dropped)} from the arm, or use a strategy that "
                f"routes it ({'; '.join(routes)})."
            ),
        )
