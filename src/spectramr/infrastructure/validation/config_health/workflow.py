"""Workflow declared + component regime."""

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.config.settings import TrainingSettings
from spectramr.domain.workflows.declaration import declared_regime, declared_task
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class WorkflowHealthChecks:
    """Workflow declared + component regime."""

    # ------------------------------------------------------------------

    def check_workflow_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """Require a coherent ``workflow:`` (imaging-regime × task) block.

        The ``workflow`` field is optional on :class:`TrainingSettings`
        (Pydantic never breaks), but a declared regime is what lets the
        rest of the audit ladder reason about axes, forward operators, and
        maturity. This check is the "optional now, required later" seam:

        - **absent** ``workflow`` (or missing ``regime``) → error;
        - regime whose :class:`Maturity` is ``STUB`` → error (the framework
          cannot run it);
        - a ``task`` the regime does not support → error.
        """  # noqa: RUF002
        from spectramr.config.schemas.enums import Maturity
        from spectramr.domain.workflows import WORKFLOW_PROFILES

        name = declared_regime(config)
        if name is None:
            # ADVISORY, not an error — deliberately. This check was authored on the
            # `public`/main branch, where `experiments/` is stripped from the tree, so
            # "absent => error" cost nothing there. On dev it is the difference between
            # a clean audit and 1,465 red arms: not one experiment YAML predates this
            # feature with a workflow: block, and this port adds none. Erroring here
            # would not "enforce" the contract, it would simply make `spectramr audit`
            # useless on every existing arm overnight.
            #
            # The guards that carry the real signal stay hard errors below (a STUB
            # regime, an unsupported regime x task pair) — those only fire on an arm
            # that DID declare, and a wrong declaration must never pass.
            #
            # Ratchet to severity="error" once the cohorts are annotated. See #283.
            return HealthCheckResult(
                passed=True,
                check_name="workflow_declared",
                message=(
                    "No workflow: block declared — the imaging regime x task contract "
                    "is un-annotated for this arm, so the axis/forward-operator/maturity "
                    "checks cannot run on it. Advisory until the cohorts are annotated "
                    "(#283), then this becomes an error."
                ),
                severity="info",
                category="workflow",
                yaml_keys=["workflow.regime"],
                # `regime:`, not `name:` -- the field was renamed on 2026-07-31
                # with posture="raise", so the old spelling is a hard
                # ValidationError, not a fold. This hint fires on every arm
                # lacking a workflow: block, i.e. during the exact migration it
                # is meant to help with.
                fix_hint=(
                    "Add e.g.\n  workflow:\n    regime: mri_structural\n    task: reconstruction"
                ),
            )

        profile = WORKFLOW_PROFILES.get(name)
        if profile is None:  # pragma: no cover - enum ⇒ profile invariant
            return HealthCheckResult(
                passed=False,
                check_name="workflow_declared",
                message=f"Regime {name.value!r} has no registered WorkflowProfile.",
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime"],
            )

        if profile.maturity is Maturity.STUB:
            return HealthCheckResult(
                passed=False,
                check_name="workflow_declared",
                message=(
                    f"Regime {name.value!r} is a STUB — the framework has no "
                    "forward operator, losses or strategy for it. Training and "
                    "inference will raise WorkflowNotImplementedError."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime"],
                fix_hint="Pick a LIVE/PARTIAL regime, or implement the stub first.",
            )

        task = declared_task(config)
        if task is not None and task not in profile.supported_tasks:
            supported = sorted(t.value for t in profile.supported_tasks)
            return HealthCheckResult(
                passed=False,
                check_name="workflow_declared",
                message=(
                    f"Task {task.value!r} is not supported by regime "
                    f"{name.value!r}. Supported: {supported}."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.task"],
                fix_hint=f"Use one of {supported}.",
            )

        return HealthCheckResult(
            passed=True,
            check_name="workflow_declared",
            message=(
                f"workflow={name.value!r} (maturity={profile.maturity.value})"
                + (f", task={task.value!r}" if task is not None else "")
            ),
            severity="info",
        )

    def check_workflow_component_regime(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject a loss/metric whose regime tag excludes the arm's declared regime.

        The per-arm companion to the maturity ledger. The ledger asks a *corpus*
        question — "is regime R backed by at least one tagged component?" — walking
        every registered component. This asks the *arm* question: for an arm that
        declares ``workflow.regime = R``, does every loss and metric it actually USES
        fit R? A ``FLOW``-tagged divergence metric or a ``PERFUSION``-tagged
        tracer-kinetic loss on an ``mri_structural`` arm is a real mis-pairing that no
        other check catches — the tags exist, the ledger reads them corpus-wide, but
        nothing had ever matched them against the arm carrying the component.

        This is what makes the multi-valued ``workflows`` tag do per-arm work: a
        component tagged ``{FUNCTIONAL, DYNAMIC}`` passes on either regime, a
        single-tagged one only on its own, and an **untagged (agnostic)** component —
        the common case, e.g. ``l1`` / ``ssim`` / ``psnr`` — always skips, never
        guesses. Absent tag = skip, mirroring every other workflow check.

        Losses and metrics only: model tags are agnostic (``None``) across the whole
        registry today, and a strategy is chosen by class, not carried in a list —
        both are out of scope here and noted as extensions.
        """
        name = declared_regime(config)
        if name is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_component_regime",
                message="No workflow declared; component-regime check skipped.",
                severity="info",
            )

        from spectramr.core.metrics.registry import MetricsRegistry
        from spectramr.models.losses.registry import LossRegistry

        def _tag(table: dict, component: str) -> frozenset | None:
            # Registries key on lower-cased canonical names; a miss (unknown or
            # untagged) yields None -> skip, the safe polarity. Alias-only names may
            # skip; that never false-positives.
            meta = table.get(component) or table.get(component.lower())
            return (meta or {}).get("workflows")

        declared: list[tuple[str, str]] = []  # (kind, name)
        losses_cfg = getattr(config, "losses", None)
        for attr in LOSS_LIST_DOMAINS:
            for entry in getattr(losses_cfg, attr, None) or []:
                if getattr(entry, "enabled", True) is False:
                    continue
                lname = (
                    getattr(entry, "name", None)
                    or getattr(entry, "loss_type", None)
                    or getattr(entry, "type", None)
                )
                if lname:
                    declared.append(("loss", str(lname)))
        val_cfg = getattr(config, "validation", None)
        for mname in (val_cfg.scoring.compute if val_cfg else None) or []:
            if mname:
                declared.append(("metric", str(mname)))

        mismatches: list[str] = []
        checked = 0
        for kind, component in declared:
            table = LossRegistry._loss_domains if kind == "loss" else MetricsRegistry._workflow_tags
            tags = _tag(table, component)
            if not tags:
                continue  # untagged / agnostic / unknown -> skip
            checked += 1
            if name not in tags:
                mismatches.append(f"{kind} {component!r} is tagged {sorted(r.value for r in tags)}")

        if mismatches:
            return HealthCheckResult(
                passed=False,
                check_name="workflow_component_regime",
                message=(
                    f"Arm declares workflow.regime={name.value!r}, but these components "
                    f"are tagged for other regimes: {'; '.join(mismatches)}. A "
                    "regime-specific loss/metric on a foreign regime is a mis-pairing "
                    "(its physics/units do not apply to this signal)."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime", "losses", "validation.metrics"],
                fix_hint=(
                    "Remove the foreign-regime component, pick one tagged for "
                    f"{name.value!r} (or untagged/agnostic), or correct workflow.regime "
                    "if the regime itself is wrong. If the component genuinely serves "
                    "several regimes, add this regime to its workflows= tag."
                ),
            )

        return HealthCheckResult(
            passed=True,
            check_name="workflow_component_regime",
            message=(
                f"{checked} regime-tagged component(s) fit workflow.regime={name.value!r}"
                if checked
                else "No regime-tagged losses/metrics declared; nothing to match."
            ),
            severity="info",
        )
