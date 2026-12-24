"""Low-field / ULF concomitant, field strength."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class FieldPhysicsHealthChecks:
    """Low-field / ULF concomitant, field strength."""

    # ============================================================
    # v6.1 — paradigm-expansion audit hooks
    # ============================================================

    def check_concomitant_requires_low_field(self, config: TrainingSettings) -> HealthCheckResult:
        """Warn if concomitant correction is on but B0 is not low-field."""
        check_name = "concomitant_requires_low_field"
        physics = getattr(config, "physics", None)
        concomitant = getattr(physics, "concomitant", None) if physics else None
        if concomitant is None or not getattr(concomitant, "enabled", False):
            return HealthCheckResult(True, check_name, "concomitant disabled.", "info")
        b0 = getattr(physics, "field_strength", None)
        if b0 is None:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "physics.concomitant.enabled=True but physics.field_strength is "
                    "unset. The concomitant correction scales as G²/(2 B0); without "
                    "B0 the operator cannot run."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=["physics.field_strength", "physics.concomitant.enabled"],
            )
        if b0 > 0.5:
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"Concomitant correction enabled at B0={b0} T. The Maxwell term "
                    f"only matters at ULF (B0 < 0.2 T); on a clinical scanner the "
                    f"correction is a no-op but adds compute."
                ),
                # passed=True with severity "warning" was invisible to the single-arm
                # audit (report.warnings needs `not passed`) and an ERROR(strict) in
                # the bulk run, which counted severities: an advisory, reported as one.
                "info",
                category="potentially_redundant",
                always_report=True,
            )
        return HealthCheckResult(
            True, check_name, "B0 is low-field — correction is appropriate.", "info"
        )

    def check_field_strength_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """ULF YAMLs must declare an explicit field_strength."""
        check_name = "field_strength_declared"
        physics = getattr(config, "physics", None)
        b0 = getattr(physics, "field_strength", None) if physics else None
        # ``metadata`` is ``dict[str, Any] | None`` — ``getattr(dict, "tags")``
        # always returns the default, so the ULF detection was dead. Read the
        # key for dicts and fall back to attribute access for objects.
        meta = getattr(config, "metadata", None)
        tags_val = meta.get("tags") if isinstance(meta, dict) else getattr(meta, "tags", None)
        is_ulf = tags_val is not None and "ulf" in str(tags_val).lower()
        if is_ulf and b0 is None:
            return HealthCheckResult(
                False,
                check_name,
                "ULF-tagged experiment must declare physics.field_strength explicitly.",
                "error",
                category="silent_fallback",
                yaml_keys=["physics.field_strength"],
            )
        return HealthCheckResult(True, check_name, "field_strength declared or non-ULF.", "info")

    def check_concomitant_required_at_ulf(self, config: TrainingSettings) -> HealthCheckResult:
        """PMPS Phase-0: every acquisition below 0.5 T must set include_concomitant.

        Schema-level auto-set covers most cases; this check catches YAMLs
        that *explicitly* pin ``include_concomitant: false`` at a low
        field strength — silently dropping the 1/B0-scaling Maxwell term
        and so producing physically wrong synthesised k-space.
        """
        check_name = "concomitant_required_at_ulf"
        data = getattr(config, "data", None)
        mc = getattr(data, "multi_contrast", None) if data else None
        if mc is None:
            return HealthCheckResult(True, check_name, "no multi_contrast block.", "info")
        params = getattr(mc, "acquisition_params", None) or []
        offenders: list[str] = []
        for p in params:
            b0 = getattr(p, "B0", 3.0)
            ic = getattr(p, "include_concomitant", None)
            if b0 < 0.5 and ic is False:
                offenders.append(f"{getattr(p, 'name', '<unnamed>')}(B0={b0}T)")
        if offenders:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "Acquisition(s) below 0.5 T have "
                    "include_concomitant=False, which silently drops the "
                    "Maxwell concomitant phase (1/B0-scaling). At ULF this "
                    "produces physically wrong synthesised k-space. "
                    f"Offenders: {', '.join(offenders)}."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=[
                    "data.multi_contrast.acquisition_params[*].include_concomitant",
                    "data.multi_contrast.acquisition_params[*].B0",
                ],
                fix_hint=(
                    "Remove the explicit `include_concomitant: false` so "
                    "the schema auto-rule (true when B0 < 0.5 T) applies, "
                    "or set it explicitly to true for low-field arms."
                ),
            )
        return HealthCheckResult(
            True, check_name, "no ULF acquisitions silently drop concomitant.", "info"
        )
