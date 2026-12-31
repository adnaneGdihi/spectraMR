"""Bloch-grounded encoder, cycle-Bloch discriminator."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class BlochGroundedHealthChecks:
    """Bloch-grounded encoder, cycle-Bloch discriminator."""

    # ──────────────────────────────────────────────────────────────────── #
    # F8 / E2 — CycleBloch requires a discriminator at audit-time.
    #
    # 2026-05-16 smoke audit found 7 runtime ``ValueError`` hits from
    # ``CycleBlochStrategy.train_step`` at
    # ``src/infrastructure/training/strategies/cycle_bloch_strategy.py:277``:
    # ``"CycleBlochStrategy requires a discriminator. Either (a) add a
    # ``discriminator:`` section to the experiment YAML under ``model:``...".
    # The check is on ``self.env.discriminator`` which is built by the
    # ModelBuilder from ``config.model.discriminator_component``. When the
    # YAML omits that block, discriminator is None and the strategy bails
    # at the first training step. Hoisting to audit-time per CLAUDE.md
    # pitfall #10. Audit anchor: TODO/audit/smoke_audit_20260516.md §F8.
    # ──────────────────────────────────────────────────────────────────── #

    _CYCLE_BLOCH_TRAINING_MODES = frozenset({"cycle_bloch", "cycle_bloch_digital_twin"})

    def check_cycle_bloch_requires_discriminator(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``CycleBlochStrategy`` requires ``model.discriminator_component``.

        The strategy unconditionally accesses ``self.env.discriminator`` in
        its training step, which the ``ModelBuilder`` only populates when
        ``config.model.discriminator_component`` is non-None.
        """
        check_name = "cycle_bloch_requires_discriminator"
        training = getattr(config, "training", None)
        if training is None:
            return HealthCheckResult(
                True,
                check_name,
                "no training block",
                "info",
            )
        mode = self._paradigm(config)
        if mode not in self._CYCLE_BLOCH_TRAINING_MODES:
            return HealthCheckResult(
                True,
                check_name,
                f"training_mode={mode!r} is not cycle_bloch.",
                "info",
            )
        model = getattr(config, "model", None)
        disc = getattr(model, "discriminator_component", None) if model is not None else None
        if disc is None:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"training.training_mode={mode!r} requires "
                    "config.model.discriminator_component to be populated. "
                    "CycleBlochStrategy raises ValueError at the first "
                    "training step when self.env.discriminator is None."
                ),
                "error",
                category="strategy_requires_schema",
                yaml_keys=["training.strategy_class", "model.discriminator_component"],
                fix_hint=(
                    "Add a `model.discriminator_component:` block to the "
                    "YAML. Minimal form: "
                    "`{discriminator_type: patch_gan_2d, in_channels: 1}`. "
                    "See src/spectramr/config/schemas/templates/v1.0_reference.yaml "
                    "for the canonical layout."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            "cycle_bloch: discriminator_component populated.",
            "info",
        )

    # ----------------------------------------------------------------
    # PMPS Phase-0 (Bloch-grounded acquisition encoder) — Tier-1 checks.
    # ----------------------------------------------------------------
    def check_bloch_grounded_requires_reference_panel(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """PMPS Phase-0: bloch_grounded conditioning requires a reference panel."""
        check_name = "bloch_grounded_requires_reference_panel"
        data = getattr(config, "data", None)
        mc = getattr(data, "multi_contrast", None) if data else None
        if mc is None or not getattr(mc, "bloch_grounded", False):
            return HealthCheckResult(True, check_name, "bloch_grounded disabled.", "info")
        panel = getattr(mc, "reference_panel", None)
        if panel is None:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "data.multi_contrast.bloch_grounded=True but no "
                    "data.multi_contrast.reference_panel is configured. The "
                    "BlochSignalEncoder needs a reference-tissue panel to "
                    "embed the acquisition vector."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=[
                    "data.multi_contrast.bloch_grounded",
                    "data.multi_contrast.reference_panel.tissues",
                ],
                fix_hint=(
                    "Add `data.multi_contrast.reference_panel.tissues: [gm, wm, csf]` at minimum."
                ),
            )
        return HealthCheckResult(True, check_name, "reference_panel configured.", "info")

    def check_acquisition_params_required_for_bloch_grounded(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """PMPS Phase-0: bloch_grounded conditioning requires acquisition_params."""
        check_name = "acquisition_params_required_for_bloch_grounded"
        data = getattr(config, "data", None)
        mc = getattr(data, "multi_contrast", None) if data else None
        if mc is None or not getattr(mc, "bloch_grounded", False):
            return HealthCheckResult(True, check_name, "bloch_grounded disabled.", "info")
        params = getattr(mc, "acquisition_params", None)
        if not params:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "data.multi_contrast.bloch_grounded=True but "
                    "data.multi_contrast.acquisition_params is empty. The "
                    "BlochSignalEncoder needs (TE, TR, TI, FA, B0) per "
                    "contrast to produce embeddings."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=[
                    "data.multi_contrast.bloch_grounded",
                    "data.multi_contrast.acquisition_params",
                ],
                fix_hint=(
                    "Populate `data.multi_contrast.acquisition_params` with "
                    "one entry per contrast (TE, TR, FA, B0 required)."
                ),
            )
        return HealthCheckResult(True, check_name, "acquisition_params populated.", "info")
