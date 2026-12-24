"""PMPS phase checks, DP, pilot, twin DPS."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ResearchHarnessHealthChecks:
    """PMPS phase checks, DP, pilot, twin DPS."""

    def check_tissue_diffusion_pretrain_requires_field_strength_conditioning(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """PMPS Phase-1: heterogeneous-corpus training needs field_strength conditioning."""
        check_name = "tissue_diffusion_pretrain_requires_field_strength_conditioning"
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        if declared_strategy_key(config) != "tissue_diffusion_pretrain":
            return HealthCheckResult(True, check_name, "not tissue_diffusion_pretrain.", "info")
        training = config.training
        fsc = getattr(training, "field_strength_conditioning", None)
        if fsc is False:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "training.field_strength_conditioning=False but PMPS "
                    "Phase-1 trains on a heterogeneous corpus that spans "
                    "multiple B0. Disable only when the corpus has a "
                    "single field strength."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=["training.field_strength_conditioning"],
                fix_hint="Set training.field_strength_conditioning: true.",
            )
        return HealthCheckResult(True, check_name, "field_strength_conditioning enabled.", "info")

    def check_data_efficiency_harness_settings_well_formed(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """PMPS Phase-4: data-efficiency harness needs settings + manifests."""
        check_name = "data_efficiency_harness_settings_well_formed"
        if self._paradigm(config) != "data_efficiency_harness":
            return HealthCheckResult(True, check_name, "not data_efficiency_harness.", "info")
        training = config.training
        settings = list(getattr(training, "settings", []) or [])
        if not settings:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "training.settings is empty. The harness needs at "
                    "least one cell (e.g. R10, R10_S100)."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=["training.settings"],
            )
        # The schema validator owns the synthetic manifest (required only when a cell uses it).
        if getattr(training, "real_paired_manifest", None) is None:
            return HealthCheckResult(
                False,
                check_name,
                "training.real_paired_manifest is unset.",
                "error",
                category="silent_fallback",
                yaml_keys=["training.real_paired_manifest"],
            )
        return HealthCheckResult(
            True,
            check_name,
            f"{len(settings)} settings configured; manifests present.",
            "info",
        )

    # ----------------------------------------------------------------
    # Phase-3 (Twin-Likelihood DPS) — Tier-1 checks.
    # ----------------------------------------------------------------
    def check_twin_dps_guidance_scales_finite_and_positive(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """λ_y, λ_M must be in (0, 1e3]."""
        check_name = "twin_dps_guidance_scales_finite_and_positive"
        if self._paradigm(config) != "twin_dps":
            return HealthCheckResult(True, check_name, "not twin_dps.", "info")
        from spectramr.config.schemas.training.vf_advanced import TwinDPSConfig

        td = self._typed_training_block(config, "twin_dps", TwinDPSConfig)
        if td is None:
            return HealthCheckResult(True, check_name, "twin_dps block absent.", "info")
        for name in ("lambda_y", "lambda_M"):
            val = float(getattr(td, name, 0.0))
            if not (0.0 < val <= 1e3):
                sev = "error" if val <= 0 else "warning"
                return HealthCheckResult(
                    False,
                    check_name,
                    f"twin_dps.{name}={val} is outside (0, 1e3].",
                    sev,
                    category="out_of_range",
                    yaml_keys=[f"training.twin_dps.{name}"],
                )
        return HealthCheckResult(True, check_name, "guidance scales OK.", "info")

    def check_chd_calibration_corpus_size(self, config: TrainingSettings) -> HealthCheckResult:
        """CHD calibration must have ≥ 200 calibration images for a meaningful DKW slack."""
        check_name = "chd_calibration_corpus_size_sufficient"
        cert = getattr(config, "certification", None)
        chd = getattr(cert, "chd", None) if cert else None
        if chd is None or not getattr(chd, "enabled", False):
            return HealthCheckResult(True, check_name, "CHD disabled.", "info")
        n = getattr(chd, "n_calibration", 0)
        if n < 200:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"certification.chd.n_calibration={n} is below the recommended "
                    f"floor (200). The DKW slack at delta=0.001 will be too wide to "
                    f"certify a useful beta."
                ),
                "warning",
                category="weak_calibration",
                yaml_keys=["certification.chd.n_calibration"],
            )
        return HealthCheckResult(True, check_name, "calibration corpus is sufficient.", "info")

    def check_pathology_test_set_size(self, config: TrainingSettings) -> HealthCheckResult:
        """PRC needs ≥ 100 pathology examples per class for a tight Hoeffding bound."""
        check_name = "pathology_test_set_size_sufficient"
        cert = getattr(config, "certification", None)
        prc = getattr(cert, "pathology_recall", None) if cert else None
        if prc is None or not getattr(prc, "enabled", False):  # noqa: SIM102
            # PRC default is enabled=False; only fire if the user opted in.
            if prc is None or not getattr(prc, "classes", None):
                return HealthCheckResult(True, check_name, "PRC not configured.", "info")
        # We can't read the manifest here cheaply; emit informational reminder.
        return HealthCheckResult(
            True,
            check_name,
            (
                f"PRC active for classes={getattr(prc, 'classes', [])}. The Hoeffding "
                f"bound at delta={getattr(prc, 'delta', 0.05)} requires ≥ 100 examples "
                f"per class — verify the manifest size before submitting."
            ),
            "info",
        )

    def check_dp_compatible_optimizer(self, config: TrainingSettings) -> HealthCheckResult:
        """DP-SGD requires a per-sample-clip-friendly optimizer (no momentum bias-state hacks)."""
        check_name = "dp_compatible_optimizer"
        # Heuristic: if training.federated.differential_privacy is on, recommend
        # a non-momentum optimizer or AdamW.
        training = getattr(config, "training", None)
        dp_on = False
        if training is not None:
            for k in ("federated", "dp", "differential_privacy"):
                sub = getattr(training, k, None)
                if sub and getattr(sub, "enabled", False):
                    dp_on = True
                    break
        if not dp_on:
            return HealthCheckResult(True, check_name, "DP-SGD disabled.", "info")
        opt = getattr(config, "optimization", None)
        opt_type = getattr(opt.optimizer, "type", "") if opt else ""
        if opt_type.lower() not in {"sgd", "adamw"}:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"DP-SGD active but optimizer_type={opt_type!r}. Use sgd or adamw "
                    f"for compatible per-sample clipping."
                ),
                "warning",
                category="dp_incompatibility",
                yaml_keys=["optimization.optimizer.type"],
            )
        return HealthCheckResult(True, check_name, "Optimizer is DP-compatible.", "info")

    def check_pilot_hardware_constraints_sane(self, config: TrainingSettings) -> HealthCheckResult:
        """Slew rate / max gradient must be physically feasible."""
        check_name = "pilot_hardware_constraints_sane"
        acq = getattr(config, "acquisition", None)
        codesign = getattr(acq, "codesign", None) if acq else None
        if codesign is None or not getattr(codesign, "enabled", False):
            return HealthCheckResult(True, check_name, "codesign disabled.", "info")
        c = codesign.constraints
        if c.slew_rate_max_T_per_m_per_s > 1000.0:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"Slew rate {c.slew_rate_max_T_per_m_per_s} T/m/s exceeds typical "
                    f"clinical hardware (200 T/m/s). PILOT solver will diverge."
                ),
                "error",
                category="hardware_infeasible",
            )
        return HealthCheckResult(True, check_name, "constraints are physically sensible.", "info")
