"""VF residual, InfoNCE, IB, nav encoder."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class VirtualFiducialHealthChecks:
    """VF residual, InfoNCE, IB, nav encoder."""

    # ----------------------------------------------------------------
    # Phase-1 (VF-Residual Conformal Calibration) — Tier-1 checks.
    # ----------------------------------------------------------------
    def check_vf_residual_marker_matrix_well_conditioned(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """vf_residual requires a well-conditioned marker basis on disk."""
        check_name = "vf_residual_marker_matrix_well_conditioned"
        cert = getattr(config, "certification", None)
        conformal = getattr(cert, "conformal", None) if cert else None
        if conformal is None or not getattr(conformal, "enabled", False):
            return HealthCheckResult(True, check_name, "conformal disabled.", "info")
        if getattr(conformal, "score_fn", "") != "vf_residual":
            return HealthCheckResult(True, check_name, "score_fn is not vf_residual.", "info")
        path = getattr(conformal, "marker_basis_path", None)
        if path is None:
            return HealthCheckResult(
                False,
                check_name,
                "score_fn='vf_residual' requires certification.conformal.marker_basis_path.",
                "error",
                category="silent_fallback",
                yaml_keys=["certification.conformal.marker_basis_path"],
            )
        try:
            from spectramr.infrastructure.calibration import marker_basis_condition_number

            kappa = marker_basis_condition_number(path)
        except FileNotFoundError:
            return HealthCheckResult(
                False,
                check_name,
                f"Marker basis not found at {path}.",
                "error",
                category="missing_artefact",
                yaml_keys=["certification.conformal.marker_basis_path"],
                fix_hint=(
                    "Generate the marker basis with the marker-design script "
                    "and store as a complex .pt tensor of shape (N, k)."
                ),
            )
        except Exception as exc:
            return HealthCheckResult(
                False,
                check_name,
                f"Loading marker basis at {path} raised {type(exc).__name__}: {exc}.",
                "error",
                category="malformed_artefact",
                yaml_keys=["certification.conformal.marker_basis_path"],
            )
        if kappa > 1e6:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"Marker basis at {path} is ill-conditioned: "
                    f"cond(M^H M) = {kappa:.3e} > 1e6. The projector "
                    f"P_M = M(M^H M)^{{-1}}M^H will be numerically unstable."
                ),
                "error",
                category="ill_conditioned_basis",
                yaml_keys=["certification.conformal.marker_basis_path"],
                fix_hint=(
                    "Regenerate the basis with a higher minimum singular-value "
                    "threshold or reduce the marker count."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"Marker basis well-conditioned: cond(M^H M) = {kappa:.3e}.",
            "info",
        )

    def check_vf_residual_exchangeability_precondition(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """vf_residual requires IID marker injection across samples.

        The exchangeability hypothesis of the Vovk theorem demands that
        the non-conformity scores be exchangeable across calibration +
        test samples. When markers are injected on a per-sample basis
        through the digital twin, that's automatic; if a YAML pins the
        same marker template for every sample (e.g. via a fixed RNG
        seed across the loader), exchangeability is broken.
        """
        check_name = "vf_residual_exchangeability_precondition"
        cert = getattr(config, "certification", None)
        conformal = getattr(cert, "conformal", None) if cert else None
        if conformal is None or not getattr(conformal, "enabled", False):
            return HealthCheckResult(True, check_name, "conformal disabled.", "info")
        if getattr(conformal, "score_fn", "") != "vf_residual":
            return HealthCheckResult(True, check_name, "score_fn is not vf_residual.", "info")
        # Best-effort: check the digital-twin marker-injection config when present.
        data = getattr(config, "data", None)
        marker_inj = None
        if data is not None:
            marker_inj = getattr(data, "marker_injection", None) or getattr(
                getattr(data, "digital_twin", None) or object(),
                "marker_injection",
                None,
            )
        if marker_inj is not None and getattr(marker_inj, "iid_across_samples", True) is False:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "data.marker_injection.iid_across_samples=False "
                    "violates the exchangeability hypothesis required by "
                    "split-conformal calibration."
                ),
                "error",
                category="silent_fallback",
                yaml_keys=["data.marker_injection.iid_across_samples"],
                fix_hint="Set data.marker_injection.iid_across_samples=True.",
            )
        return HealthCheckResult(
            True,
            check_name,
            "Exchangeability precondition holds (or is unset, defaulting to IID).",
            "info",
        )

    def check_infonce_effective_batch_size_sufficient(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """data.batch_size * grad_accum + memory_bank_size >= K (InfoNCE tightness)."""
        check_name = "infonce_effective_batch_size_sufficient"
        if self._paradigm(config) != "ib_vf":
            return HealthCheckResult(True, check_name, "not ib_vf.", "info")
        from spectramr.config.schemas.training.vf_advanced import IBVFConfig

        ib = self._typed_training_block(config, "ib_vf", IBVFConfig)
        if ib is None:
            return HealthCheckResult(True, check_name, "ib_vf block absent.", "info")
        batch_size = int(
            getattr(
                getattr(getattr(config, "data", object()), "loader", None),
                "batch_size",
                1,
            )
        )
        grad_accum = int(
            getattr(
                getattr(getattr(config, "optimization", object()), "gradient", None),
                "accumulation_steps",
                1,
            )
        )
        bank = int(getattr(ib, "memory_bank_size", 0))
        K = int(getattr(ib, "infonce_negatives_K", 32))
        effective = batch_size * grad_accum + bank
        if effective < K:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"Effective negatives = batch_size({batch_size}) * "
                    f"grad_accum({grad_accum}) + memory_bank_size({bank}) "
                    f"= {effective}, but ib_vf.infonce_negatives_K = {K}. "
                    f"InfoNCE-tightness requires effective >= K [CPC, Theorem 1]."
                ),
                "error",
                category="insufficient_negatives",
                yaml_keys=[
                    "data.batch_size",
                    "optimization.gradient.accumulation_steps",
                    "training.ib_vf.memory_bank_size",
                    "training.ib_vf.infonce_negatives_K",
                ],
                fix_hint=(
                    "Raise data.batch_size, increase gradient_accumulation_steps, "
                    "or enable training.ib_vf.memory_bank_size > 0."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"Effective negatives {effective} >= K={K}.",
            "info",
        )

    def check_ib_beta_positive(self, config: TrainingSettings) -> HealthCheckResult:
        """Warn if both IB weights are zero (strategy degenerates to plain VF)."""
        check_name = "ib_beta_positive"
        if self._paradigm(config) != "ib_vf":
            return HealthCheckResult(True, check_name, "not ib_vf.", "info")
        from spectramr.config.schemas.training.vf_advanced import IBVFConfig

        ib = self._typed_training_block(config, "ib_vf", IBVFConfig)
        if ib is None:
            return HealthCheckResult(True, check_name, "ib_vf block absent.", "info")
        if float(ib.beta_plus) <= 0 and float(ib.beta_minus) <= 0:
            return HealthCheckResult(
                False,
                check_name,
                (
                    "Both ib_vf.beta_plus and ib_vf.beta_minus are 0 — the "
                    "strategy degenerates to plain virtual-fiducial. Switch "
                    "training_mode to 'virtual_fiducial' instead."
                ),
                "warning",
                category="paradigm_degeneracy",
                yaml_keys=["training.ib_vf.beta_plus", "training.ib_vf.beta_minus"],
            )
        return HealthCheckResult(True, check_name, "IB weights non-trivial.", "info")
