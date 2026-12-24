"""Metric channels, NR research mode, backends."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class MetricHealthChecks:
    """Metric channels, NR research mode, backends."""

    # Metrics with channel-count constraints AT THE INCEPTION/VGG INPUT.
    # The actual spectramr.core.metrics.evaluation_metrics implementations
    # auto-adapt channels before forwarding:
    #   - FID  (line 914-917, 941-944) : 1→repeat to 3 ; 3→pass-through.
    #          Anything else (2, 4, 8, …) falls through to InceptionV3
    #          unchanged and DOES error. So enforce {1, 3}.
    #   - LPIPS (line 1465-1476)       : 1→repeat ; 3→pass ; >3→take[:3];
    #          else (e.g. 2)→mean+repeat. Handles every count gracefully.
    # We previously listed FID as {3} only and LPIPS as {1, 3} only —
    # both were stricter than the runtime, producing ~12 false positives
    # per smoke run.
    _METRIC_CHANNEL_CONSTRAINTS: dict[str, tuple[int, ...]] = {  # noqa: RUF012
        "compute_fid": (1, 3),
        # compute_lpips intentionally omitted: LPIPS handles any count.
    }

    def check_metric_channel_compatibility(
        self, config: TrainingSettings
    ) -> list[HealthCheckResult]:
        """Flag metrics that won't accept the model's effective output channel count.

        FID expects 3 (RGB), LPIPS expects 1 or 3. The 226 FID failures
        on ``dummy_graph_cold_diffusion`` come from feeding 8-channel
        coil data into FID and getting silent NaN.
        """
        results: list[HealthCheckResult] = []
        metrics_cfg = getattr(config, "metrics", None)
        model_cfg = getattr(config, "model", None)
        if metrics_cfg is None or model_cfg is None:
            return results
        out_channels = int(getattr(model_cfg, "out_channels", 1) or 1)
        if self._strategy_predicts_distribution_params(config):
            # The metrics score the point estimate, which has the target's width.
            out_channels = int(config.data.domain.target_channels)

        for flag, allowed in self._METRIC_CHANNEL_CONSTRAINTS.items():
            if not bool(getattr(metrics_cfg, flag, False)):
                continue
            if out_channels in allowed:
                continue
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="metric_channel_compatibility",
                    message=(
                        f"metrics.{flag}=true but model.out_channels={out_channels}; "
                        f"this metric only accepts {sorted(allowed)} channels and "
                        f"will silently fail / return NaN at validation."
                    ),
                    severity="error",
                    category="metric_channel_compatibility",
                    yaml_keys=[f"metrics.{flag}", "model.out_channels"],
                    fix_hint=(
                        f"Either set metrics.{flag}=false OR add a "
                        f"channel-collapse step (e.g. magnitude / coil RSS) "
                        f"to make the validation tensor {sorted(allowed)} channels."
                    ),
                )
            )
        if not results:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="metric_channel_compatibility",
                    message="All declared metrics are channel-compatible with the model output.",
                    severity="info",
                    category="metric_channel_compatibility",
                )
            )
        return results

    def check_nr_metrics_research_mode(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1: the no-reference (NR) metric battery is research-mode / offline-only.

        Spec §6, scoped to the research-mode contract: NR metrics are
        validation-pending and run ONLY through the offline meta-evaluation
        harness (``spectramr meta-evaluate --nr-battery``) — never during
        training. This check (a) catches a typo'd metric key (error) and
        (b) warns if a *training* config lists NR metrics in
        ``metrics.nr.enabled_metrics``, since they will NOT be computed during
        training (avoids the silent-no-op of pitfall #15 — the knob is read,
        validated, and its research-mode status surfaced).
        """
        results: list[HealthCheckResult] = []
        metrics_cfg = getattr(config, "metrics", None)
        nr_cfg = getattr(metrics_cfg, "nr", None) if metrics_cfg is not None else None
        if nr_cfg is None:
            return results
        enabled = tuple(getattr(nr_cfg, "enabled_metrics", ()) or ())
        if not enabled:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="nr_metrics_research_mode",
                    message="No NR metrics listed; nothing to validate.",
                    severity="info",
                )
            )
            return results

        from spectramr.core.metrics.registry import MetricsRegistry

        unknown = [k for k in enabled if not MetricsRegistry.is_registered(k)]
        if unknown:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="nr_metrics_research_mode",
                    message=f"metrics.nr.enabled_metrics lists unregistered metrics: {sorted(unknown)}",
                    severity="error",
                    category="silent_fallback",
                    yaml_keys=["metrics.nr.enabled_metrics"],
                    fix_hint="Remove the typo or import the module that registers it.",
                )
            )

        # Research-mode warning: NR metrics never run during training.
        results.append(
            HealthCheckResult(
                passed=True,
                check_name="nr_metrics_research_mode",
                message=(
                    f"{len(enabled)} NR metric(s) listed in metrics.nr.enabled_metrics "
                    "are RESEARCH-MODE / validation-pending and are NOT computed during "
                    "training — they run only via the offline harness "
                    "`spectramr meta-evaluate --nr-battery`."
                ),
                severity="warning",
                category="silent_fallback",
                yaml_keys=["metrics.nr.enabled_metrics", "metrics.nr.research_mode"],
                fix_hint=(
                    "Expected for research configs. To validate the battery run "
                    "`spectramr meta-evaluate --nr-battery`; these metrics do not "
                    "affect training/early-stopping."
                ),
            )
        )
        return results

    def check_metric_backend_available(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Fail fast when a requested validation metric has no importable backend.

        torchmetrics-backed metrics (ms_ssim / uqi / kid / fid) report ``NaN`` for the
        WHOLE run when torchmetrics cannot be imported (undeclared dep, or the
        ``huggingface-hub>=1.0`` conflict). LPIPS falls back to the ``lpips`` package, so
        it is only unbacked when BOTH are absent. Catching this at config-health time
        turns a 150k-iter run that silently NaNs a metric — and, if that metric drives
        early stopping / primary_metric, corrupts checkpoint selection — into a loud
        startup error (pitfalls #10/#18). The remedy is an env re-sync on the cluster;
        the check does not fabricate a value.
        """
        from spectramr.core.metrics import evaluation_metrics as em
        from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import (
            torchmetrics_import_error,
        )

        check_name = "metric_backend_available"
        from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
            validation_metric_set,
        )

        # The set validation scores: scoring.compute, else metrics.compute (one owner).
        strategy_cls = self._resolve_strategy_class(config) or object
        try:
            raw = validation_metric_set(config, strategy_cls).registry
        except (TypeError, ValueError) as exc:
            # An unowned or repeated name is the name checks' finding, not this one's.
            return [
                HealthCheckResult(True, check_name, f"metric set unresolved ({exc}); n/a.", "info")
            ]
        names = {str(m).lower() for m in raw}
        # These torchmetrics-only metrics have no fallback; lpips falls back to `lpips`.
        no_fallback = {"ms_ssim", "msssim", "uqi", "kid", "fid"}
        # Probing imports torchmetrics.image (+ transformers, ~2 s), so only when a
        # requested metric could need it.
        if not names & (no_fallback | {"lpips"}) or em.torchmetrics_available():
            return [HealthCheckResult(True, check_name, "metric backends available.", "info")]

        unbacked = sorted(names & no_fallback)
        if "lpips" in names:
            try:
                import lpips  # noqa: F401
            except ImportError:
                unbacked.append("lpips")
        if not unbacked:
            return [
                HealthCheckResult(
                    True,
                    check_name,
                    "requested metric backends available (lpips fallback ok).",
                    "info",
                )
            ]
        return [
            HealthCheckResult(
                passed=False,
                check_name=check_name,
                message=(
                    f"validation.metrics requests {unbacked} but torchmetrics is not "
                    f"importable ({torchmetrics_import_error()!r}); these would report "
                    "NaN for the entire run instead of a real score."
                ),
                severity="error",
                category="metric_backend",
                yaml_keys=["validation.metrics"],
                fix_hint=(
                    "Re-sync the env: `pip install -e '.[dev]'` (torchmetrics needs "
                    "huggingface-hub<1.0). Or drop the unbacked metric(s) from "
                    "validation.scoring."
                ),
            )
        ]
