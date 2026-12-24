"""Results, report, fatal set."""

import json
import logging
from dataclasses import asdict, dataclass, field

#: Checks whose failure means the run CANNOT succeed, so the pipeline aborts
#: before ``bootstrap.build_container`` instead of warning and continuing.
#:
#: The admission rule is deliberately narrow, and it is about *certainty*, not
#: severity: an entry is added when a failure makes the run impossible (the builder
#: raises on it regardless, so membership changes WHERE the run dies, not WHETHER),
#: or, by owner decision, when the run would train but could not produce the
#: measurement it was configured to report (``context_metrics_routed``).
#:
#: Every other error-severity check stays non-fatal on purpose. There are ~150 of
#: them and many fire on configs that genuinely train (a wrong-but-runnable
#: claim, a suspicious-but-legal combination); promoting them wholesale would
#: turn this gate into a blanket refusal. Adding one is a per-check judgement.
FATAL_HEALTH_CHECKS: frozenset[str] = frozenset(
    {
        # Channel/domain mismatch — the model cannot consume what the data
        # pipeline emits. Fail-fast since the audit ladder's introduction.
        "domain_alignment",
        # parallel.strategy='deepspeed' without the [deepspeed] extra. The check
        # message said "the run would fail after building the whole training
        # environment" and the pipeline then did exactly that: on a cluster node
        # the arm validated data, resolved the device and built the environment
        # before DeepSpeedUnavailableError. Nothing recovers an absent import.
        "deepspeed_extra_installed",
        # A strategy whose own modules the parallel wrapper cannot reach: ranks
        # diverge or read shards, and the director raises on it anyway.
        "strategy_parallel_compat",
        # node_local on a route that cannot stage its files: the instantiator raises
        # on every such build, so refusing before the environment is built loses nothing.
        "staging_routes_wired",
        # A metric needing MetricContext.noise_cov on an arm with no noise level raises at
        # the first validation batch, after the training it was meant to score.
        "noise_covariance_supplied",
        # A pre_loss_target chain whose target width is not out_channels raises
        # [DomainMismatch] at the first train step (base.train_step's width guard).
        "pre_loss_target_channel_resolution",
        # A context metric on a strategy that never hands it its context trains to the end
        # without that measurement; refused before training by owner decision (2026-11-21).
        "context_metrics_routed",
        # A metric the cohort retired raises in the metrics computers at the first train
        # step; refused before training by owner decision (2026-11-23).
        "cohort_metric_refusal",
    }
)


logger = logging.getLogger("spectramr.infrastructure.validation.config_health_checker")


@dataclass
class HealthCheckResult:
    """Result of a configuration health check.

    The optional ``category`` / ``yaml_keys`` / ``fix_hint`` fields make
    the result machine-readable for the audit aggregator. Older callers
    that only supply ``passed`` / ``check_name`` / ``message`` /
    ``severity`` continue to work.

    ``always_report`` separates *advisory* from *invisible*. ``log_summary``
    renders a result only when it did not pass, so an ``info``-severity check
    that returns ``passed=True`` by design -- the polarity that keeps it from
    gating the audit -- could not put a character in a training log. Setting
    this flag emits the message at ``info`` without touching ``report.passed``
    or ``report.warnings``, so the check stays non-gating and becomes legible.
    """

    passed: bool
    check_name: str
    message: str
    severity: str = "warning"  # "warning", "error", "info"
    # Structured-diagnostic fields (audit ladder spec, 2026-05-03):
    category: str | None = None
    yaml_keys: list[str] = field(default_factory=list)
    fix_hint: str | None = None
    # Opt-in, and deliberately NOT `severity == "info"`: 140 of the 141 results
    # on a real arm are passing info results, and 16 of those carry a category,
    # nearly all of them "not applicable" / "check skipped". Gating on either
    # would bury the findings in the confirmations, which is the failure mode
    # this field exists to avoid. A check sets it on the branch that states a
    # finding, never on its n/a branches.
    always_report: bool = False

    def __str__(self) -> str:
        icon = "✅" if self.passed else ("❌" if self.severity == "error" else "⚠️")
        suffix = ""
        if not self.passed and self.fix_hint:
            suffix = f"\n     fix: {self.fix_hint}"
        return f"{icon} [{self.check_name}] {self.message}{suffix}"

    def __rich__(
        self,
    ) -> "Text":  # noqa: F821  (rich.text.Text — string-quoted for lazy import)
        """Rich-aware rendering. Falls back to plain ``__str__`` on non-TTY consoles.

        Round-11 (2026-05-17): adds ANSI color when stdout is a TTY so the
        ``python -m spectramr.cli audit`` output is readable at a glance on the
        cluster (and locally). When piped / non-TTY, rich strips styles and
        the rendered output is identical to ``__str__`` — CI / grep / JSON
        consumers are unaffected.
        """
        from rich.text import Text

        if self.passed:
            icon, icon_style = "✅", "green"
        elif self.severity == "error":
            icon, icon_style = "❌", "bold red"
        else:
            icon, icon_style = "⚠", "yellow"
        text = Text()
        text.append(f"{icon} ", style=icon_style)
        text.append(f"[{self.check_name}] ", style="cyan")
        text.append(self.message)
        if not self.passed and self.fix_hint:
            text.append("\n     fix: ", style="dim")
            text.append(self.fix_hint, style="italic")
        return text

    def to_dict(self) -> dict:
        """Return a JSON-serialisable view of the result."""
        return asdict(self)


@dataclass
class HealthCheckReport:
    """Aggregated health check results."""

    results: list[HealthCheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Overall pass status (no errors)."""
        return not any(r.severity == "error" and not r.passed for r in self.results)

    @property
    def warnings(self) -> list[HealthCheckResult]:
        """Get all warnings."""
        return [r for r in self.results if not r.passed and r.severity == "warning"]

    @property
    def errors(self) -> list[HealthCheckResult]:
        """Get all errors."""
        return [r for r in self.results if not r.passed and r.severity == "error"]

    def log_summary(self) -> None:
        """Log a summary of the health check.

        Non-passing results are rendered at their severity, and passing ones
        that set ``always_report`` at ``info``. Neither branch reads or writes
        the aggregate verdicts -- ``passed`` / ``warnings`` / ``errors`` count
        only non-passing results, so making an advisory visible here cannot
        change any surface's exit code.
        """
        passed_count = sum(1 for r in self.results if r.passed)
        total = len(self.results)

        logger.info(f"Config Health: {passed_count}/{total} checks passed")

        for result in self.results:
            if not result.passed:
                log_fn = logger.error if result.severity == "error" else logger.warning
                log_fn(str(result))
            elif result.always_report:
                # A passing advisory. Emitted at `info` -- the same level as the
                # `Config Health: n/m` line above, so wherever the summary
                # survives the sink's level clamp this does too -- and read by
                # nothing that decides pass/fail.
                logger.info(str(result))

    def to_dict(self) -> dict:
        """Return the report as a JSON-serialisable dict.

        Schema:
            ``{"passed": bool, "n_errors": int, "n_warnings": int,
              "results": [HealthCheckResult.to_dict(), ...]}``
        """
        return {
            "passed": self.passed,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Return the report serialised to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)
