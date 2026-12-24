"""The Tier-0/1 audit report and its verdict: one owner for ``audit`` and ``train``.

``spectramr audit`` and ``spectramr train`` used to judge the same config by different
rules: the audit failed on every error (and, under ``--strict``, every warning), while
``train`` aborted only on ``FATAL_HEALTH_CHECKS`` and logged the rest. An arm could
therefore train on a config the strict audit rejected. Both now build the report here
and read its verdict through :func:`audit_exit_code`; ``train`` enforces the strict
verdict for an arm that opts in with ``audit.enforce_at_train: true``.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport


def audit_report(
    config_path: str | None,
    config: Any,
    *,
    health_report: HealthCheckReport | None = None,
) -> HealthCheckReport:
    """The Tier-0/1 report every audit surface shares: the witness ladder and the arm's
    ``PLAN.bend`` proof, bridged.

    Waivers are applied here, so an arm that acknowledges a warning by name is judged
    the same way by the audit and by ``train``. ``health_report`` is the run's own
    ``ConfigHealthChecker`` report when the caller already holds it.
    """
    from spectramr.infrastructure.validation.audit_waivers import apply_audit_waivers
    from spectramr.infrastructure.validation.witness import (
        Tier,
        WitnessSubject,
        run_witnesses,
    )
    from spectramr.infrastructure.validation.witness.checks.legacy_adapters import (
        verdict_to_health_result,
    )

    subject = WitnessSubject.for_audit(
        config_path=config_path, settings=config, health_report=health_report
    )
    from spectramr.infrastructure.validation.plan_facts.plan_audit import plan_verdicts

    verdicts = run_witnesses(subject, tiers=frozenset({Tier.T0, Tier.T1}))
    # The plan is proven here, not as a registered witness: bootstrap runs every T0/T1
    # witness at each container build, and a bend call there would slow every run start.
    verdicts = [*verdicts, *plan_verdicts(config)]
    verdicts = apply_audit_waivers(verdicts, subject.raw_config)
    return HealthCheckReport(results=[verdict_to_health_result(v) for v in verdicts])


def audit_exit_code(report: HealthCheckReport, *, strict: bool, probe_failed: bool = False) -> int:
    """0 clean, 1 warnings under non-strict, 2 rejected (any error, or a warning when strict)."""
    if not report.passed or probe_failed:
        return 2
    if report.warnings:
        return 2 if strict else 1
    return 0


def enforces_strict_audit(config: Any) -> bool:
    """Whether the arm opted into the train-time strict audit (``audit.enforce_at_train``)."""
    audit = getattr(config, "audit", None)
    return bool(getattr(audit, "enforce_at_train", False))


def strict_audit_refusal(
    config: Any,
    config_path: str | None = None,
    *,
    health_report: HealthCheckReport | None = None,
) -> str | None:
    """Why ``train`` must refuse this arm, or None when it may run.

    None when the arm has not opted in. Otherwise the strict audit verdict decides: the
    refusal names every finding so the cluster log says what to fix.
    """
    if not enforces_strict_audit(config):
        return None
    report = audit_report(config_path, config, health_report=health_report)
    if audit_exit_code(report, strict=True) == 0:
        return None
    findings = [*report.errors, *report.warnings]
    lines = "; ".join(f"{r.check_name}: {r.message}" for r in findings)
    return (
        f"audit.enforce_at_train is set and the strict audit rejects this config "
        f"({len(findings)} finding(s)): {lines}. Run `spectramr audit <config>` for fix hints."
    )
