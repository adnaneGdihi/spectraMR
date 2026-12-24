"""Curriculum targets."""

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class CurriculumHealthChecks:
    """Curriculum targets."""

    def check_curriculum_targets_consumed(self, config: TrainingSettings) -> HealthCheckResult:
        """A ``loss_schedule`` target must be consumed by something, else the ramp is a
        silent no-op (pitfall #16). For the MRIxFields2026 leads the consumed set is
        known (the strategy's inline terms + the declarative image losses); a target
        outside it is almost certainly a typo that would never fire.
        """
        check_name = "curriculum_targets_consumed"
        training = getattr(config, "training", None)
        mode = self._paradigm(config)
        strat = (getattr(training, "strategy_class", "") or "") if training else ""
        keys = {mode, strat}
        sched = getattr(config, "loss_schedule", None)
        if sched is None or not getattr(sched, "enabled", False):
            return HealthCheckResult(True, check_name, "no loss_schedule configured.", "info")
        # Only scope-check the arms whose consumed target set we know precisely.
        inline: set[str] = set()
        if "field_cocycle" in keys:
            inline = {
                "adversarial",
                "cocycle_consistency",
                "field_identity",
                "latent_cycle",
            }
        elif "bloch_synth" in keys:
            # segmentation_dice is the alias the strategy also consumes
            # (sched.get("seg_consistency", sched.get("segmentation_dice", ...))).
            inline = {
                "seg_consistency",
                "segmentation_dice",
                "bloch_source_consistency",
                "dispersion_prior",
            }
        else:
            return HealthCheckResult(
                True, check_name, f"target-consumption not scoped for {mode!r}.", "info"
            )
        declared: set[str] = set()
        losses_cfg = getattr(config, "losses", None)
        if losses_cfg is not None:
            for attr in LOSS_LIST_DOMAINS:
                for entry in getattr(losses_cfg, attr, None) or []:
                    name = getattr(entry, "name", None) or (
                        entry.get("name") if isinstance(entry, dict) else None
                    )
                    if name:
                        declared.add(str(name))
        consumable = inline | declared
        targets = {getattr(r, "target", None) for r in getattr(sched, "rules", []) or []}
        orphans = sorted(t for t in targets if t and t not in consumable)
        if orphans:
            return HealthCheckResult(
                False,
                check_name,
                f"loss_schedule targets {orphans} are consumed by nothing "
                f"(strategy inline terms {sorted(inline)} or declared image losses "
                f"{sorted(declared)}); the ramp would silently no-op.",
                "warning",
                category="facade",
                yaml_keys=["loss_schedule.rules"],
                fix_hint="target a real inline term or a declared losses.image_losses "
                "entry (nonzero base weight).",
            )
        return HealthCheckResult(
            True,
            check_name,
            f"all {len(targets)} loss_schedule target(s) are consumed.",
            "info",
        )

    def check_curriculum_targets_resolvable(self, config: TrainingSettings) -> HealthCheckResult:
        """Every ``loss_schedule`` target must have a base weight the controller can
        resolve, or the run dies AT THE TRIGGER ITERATION — hours in, on a config that
        passed audit.

        ``LossScheduleController._apply_action`` reads ``self._base_weight(target)``
        unconditionally, and that goes through the loss-weight SSOT
        (:func:`~spectramr.models.losses.weights.build_loss_weight_table`), which sees
        only the ``losses.*`` block. A term whose weight lives solely in a strategy
        block (``training.field_cocycle.cocycle_weight``,
        ``training.bloch_synth.seg_consistency_weight``, ...) is invisible there, so
        ``resolve_loss_weight`` correctly refuses to invent one and raises
        ``ConfigurationError`` (CLAUDE.md #9/#13b).

        This is deliberately NOT the same question as
        :meth:`check_curriculum_targets_consumed`, which asks whether anything READS
        the ramp (facade lens, pitfall #16). ``field_cocycle_anyfield`` passed that
        check — ``cocycle_consistency`` is genuinely consumed by the strategy — and
        still died 22 minutes into the 2026-07-23 sweep because the *base* was
        unresolvable. Consumed and resolvable are independent properties; both need a
        guard.
        """
        check_name = "curriculum_targets_resolvable"
        sched = getattr(config, "loss_schedule", None)
        if sched is None or not getattr(sched, "enabled", False):
            return HealthCheckResult(True, check_name, "no loss_schedule configured.", "info")
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.models.losses.weights import build_loss_weight_table

        table = build_loss_weight_table(getattr(config, "losses", None))
        unresolvable: list[str] = []
        for rule in getattr(sched, "rules", []) or []:
            target = getattr(rule, "target", None)
            if not target:
                continue
            try:
                # Same call the controller makes (iteration past any warm-up gate).
                table.weight(target, iteration=1_000_000)
            except ConfigurationError:
                unresolvable.append(f"{getattr(rule, 'name', '?')}->{target}")
        if unresolvable:
            return HealthCheckResult(
                False,
                check_name,
                f"loss_schedule rule(s) {sorted(unresolvable)} target a term whose "
                "base weight is declared nowhere in `losses.*`; "
                "LossScheduleController raises ConfigurationError the moment the rule "
                "fires (mid-run, after the trigger iteration).",
                "error",
                category="configuration",
                yaml_keys=["loss_schedule.rules", "losses.image_losses"],
                fix_hint="declare each target on the loss-weight SSOT, e.g. add "
                "`- {name: <target>, weight: <base>}` to `losses.image_losses`. If "
                "the strategy computes the term inline, also list it in that "
                "strategy's `inline_losses` declaration so the fold does not "
                "double-count it.",
            )
        return HealthCheckResult(
            True,
            check_name,
            f"all {len(getattr(sched, 'rules', []) or [])} loss_schedule target(s) "
            "resolve a base weight.",
            "info",
        )
