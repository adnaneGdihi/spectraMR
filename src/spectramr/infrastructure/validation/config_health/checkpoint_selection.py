"""Early stopping, best metric, selection rule, epochs mutex."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class CheckpointSelectionHealthChecks:
    """Early stopping, best metric, selection rule, epochs mutex."""

    def check_early_stopping_metric_compatibility(
        self, config: TrainingSettings
    ) -> list[HealthCheckResult]:
        """Flag ``early_stopping.metric`` that almost-certainly won't appear in val.

        We can't enumerate the strategy's full validation metric set
        without instantiating it, but we can spot the single most common
        bug from the smoke run: a cascading-resolution / multi-scale
        validation pipeline emits ``val_<metric>_<level>x`` keys (e.g.
        ``val_mse_2x``) but the YAML asks for the un-suffixed form.
        """
        results: list[HealthCheckResult] = []
        es_cfg = getattr(config, "early_stopping", None)
        if es_cfg is None or not getattr(es_cfg, "enabled", False):
            return results
        metric = getattr(es_cfg, "metric", None)
        if not metric:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="early_stopping_metric_compatibility",
                    message="early_stopping.enabled=true but early_stopping.metric is empty.",
                    severity="error",
                    category="early_stopping_metric",
                    yaml_keys=["early_stopping.metric", "early_stopping.enabled"],
                    fix_hint="Set early_stopping.metric to a key produced by validation.",
                )
            )
            return results

        # Heuristic: cascading SR / multi-scale strategies append _Nx.
        cascading = getattr(
            getattr(config, "training", None), "cascading_super_resolution", None
        ) or getattr(getattr(config, "data", None), "multi_scale", None)
        if cascading and not any(metric.endswith(f"_{n}x") for n in (2, 3, 4, 5, 6, 8)):
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="early_stopping_metric_compatibility",
                    message=(
                        f"early_stopping.metric={metric!r} but the strategy emits "
                        f"cascading-scale keys like {metric}_2x. Early stopping "
                        f"will never trigger because the metric never appears."
                    ),
                    severity="warning",
                    category="early_stopping_metric",
                    yaml_keys=["early_stopping.metric"],
                    fix_hint=(
                        f"Set early_stopping.metric to the actual key (e.g. "
                        f"'{metric}_2x') OR disable cascading_super_resolution."
                    ),
                )
            )
        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="early_stopping_metric_compatibility",
                    message=f"early_stopping.metric={metric!r} is compatible with "
                    "the validation pipeline.",
                    severity="info",
                    category="early_stopping_metric",
                )
            )
        return results

    def check_selection_rule_metrics_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """A selection rule composes ring and guard metrics that the arm must compute.

        ``validation.selection.rule`` other than ``none`` reads the ring NRMSE, power ratio
        and target SNR and the 8x fabrication and nse_hall guards. An arm that does not list
        them in ``validation.scoring.compute`` gets no composite, so its early stopping and
        best-checkpoint selection would name a key that is never stamped.
        """
        check_name = "selection_rule_metrics_declared"
        from spectramr.config.schemas.enums import SelectionRule  # noqa: I001
        from spectramr.infrastructure.training.strategies.selection_rules import required_metrics

        from spectramr.core.cascade_levels import resolve_cascade_levels

        validation = getattr(config, "validation", None)
        selection = getattr(validation, "selection", None)
        rule = getattr(selection, "rule", SelectionRule.NONE)
        rungs = list(getattr(selection, "guard_accelerations", None) or [8.0])
        if SelectionRule(rule) is SelectionRule.NONE:
            # Authored counts even at the default value: under rule none nothing reads it.
            authored = "guard_accelerations" in getattr(selection, "model_fields_set", set())
            if authored or rungs != [8.0]:
                return HealthCheckResult(
                    False,
                    check_name,
                    f"validation.selection.guard_accelerations={rungs} is set but rule is none, "
                    "so no guard reads it.",
                    "error",
                    category="selection_rule_unmet",
                    yaml_keys=[
                        "validation.selection.guard_accelerations",
                        "validation.selection.rule",
                    ],
                    fix_hint="Declare a guarded rule, or remove guard_accelerations.",
                )
            return HealthCheckResult(True, check_name, "no selection rule declared.", "info")
        validated = {float(level) for level in resolve_cascade_levels(validation)}
        unvalidated = [r for r in rungs if float(r) not in validated]
        if unvalidated:
            return HealthCheckResult(
                False,
                check_name,
                f"validation.selection.guard_accelerations {unvalidated} are not cascade rungs "
                f"({sorted(validated)}), so their guard metrics are never stamped.",
                "error",
                category="selection_rule_unmet",
                yaml_keys=["validation.selection.guard_accelerations", "validation.cascade.levels"],
                fix_hint="Guard only rungs the cascade validates, or add them to validation.cascade.levels.",
            )
        compute = getattr(getattr(validation, "scoring", None), "compute", None)
        declared = set(compute) if isinstance(compute, list) else set()
        missing = sorted(set(required_metrics(rule)) - declared)
        if not missing:
            return HealthCheckResult(
                True,
                check_name,
                f"selection rule {rule} metrics declared; guards at {rungs}.",
                "info",
            )
        return HealthCheckResult(
            False,
            check_name,
            f"validation.selection.rule={rule} needs {missing} in validation.scoring.compute; "
            "without them the composite is never stamped.",
            "error",
            category="selection_rule_unmet",
            yaml_keys=["validation.selection.rule", "validation.scoring.compute"],
            fix_hint="List the missing metrics in validation.scoring.compute, or set rule to none.",
        )

    def check_best_metric_matches_early_stopping(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``metrics.best_metric_name`` must not contradict the live selector.

        Checkpoint selection has ONE live owner: ``early_stopping.metric``,
        resolved by ``EarlyStoppingService`` and consumed by ``save_best``.
        ``metrics.best_metric_name`` is inert for selection -- it is read by the
        witness check and the reporting layer, nothing else -- so an arm whose
        two spellings disagree writes a report naming a metric that did NOT pick
        its checkpoint.

        Measured across ``experiments/``: 126 arms disagree, and on **75** of
        them early stopping is enabled, so a wrong selection really happens.

        Severities:

        - ``info`` (passes): the two agree, or only one is declared, or early
          stopping is disabled so no selection happens and the key is decorative.
        - ``error``: they disagree while early stopping is enabled.
        """
        check_name = "best_metric_matches_early_stopping"
        early = getattr(config, "early_stopping", None)
        metrics = getattr(config, "metrics", None)
        if early is None or metrics is None:
            return HealthCheckResult(True, check_name, "no selector blocks declared", "info")
        if not getattr(early, "enabled", False):
            return HealthCheckResult(
                True,
                check_name,
                "early stopping disabled — no checkpoint selection happens, so "
                "metrics.best_metric_name selects nothing either way",
                "info",
            )
        # DECLARED, not defaulted. `metrics.best_metric_name` defaults to
        # 'val_loss' and `best_metric_mode` to MIN, so an arm that sets only
        # `early_stopping.metric` parses with a value it never wrote -- and
        # comparing that would report a contradiction the author did not make,
        # on 109 inprogress arms. Pydantic records what was actually supplied.
        supplied = getattr(metrics, "model_fields_set", None)
        if supplied is not None and "best_metric_name" not in supplied:
            return HealthCheckResult(
                True,
                check_name,
                "metrics.best_metric_name is not declared — nothing contradicts "
                "the live early_stopping selector",
                "info",
            )
        live_name = getattr(early, "metric", None)
        declared_name = getattr(metrics, "best_metric_name", None)

        # `.value` first: both spellings resolve to a `MetricMode`, and printing
        # the enum repr would put "MetricMode.MAX" in a message whose whole job
        # is to be compared against a YAML line that reads `max`.
        def _mode(raw: object) -> str:
            return str(getattr(raw, "value", raw) or "")

        live_mode = _mode(getattr(early, "mode", ""))
        declared_mode = (
            _mode(getattr(metrics, "best_metric_mode", ""))
            if supplied is None or "best_metric_mode" in supplied
            else ""
        )
        clashes = []
        if live_name and declared_name and str(live_name) != str(declared_name):
            clashes.append(
                f"metrics.best_metric_name={declared_name!r} vs early_stopping.metric={live_name!r}"
            )
        if live_mode and declared_mode and live_mode != declared_mode:
            clashes.append(
                f"metrics.best_metric_mode={declared_mode!r} vs early_stopping.mode={live_mode!r}"
            )
        if not clashes:
            return HealthCheckResult(
                True,
                check_name,
                f"selector agrees across both spellings ({live_name!r}, {live_mode!r})",
                "info",
            )
        return HealthCheckResult(
            False,
            check_name,
            "checkpoint selection is declared two ways and they disagree: "
            + "; ".join(clashes)
            + ". early_stopping is the LIVE one; metrics.best_metric_name is read "
            "only by the witness check and the report, so this run would select on "
            f"{live_name!r} while its report named {declared_name!r}. Make them "
            "match, or drop metrics.best_metric_name.",
            "error",
        )
