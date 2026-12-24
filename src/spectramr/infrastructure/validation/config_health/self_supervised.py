"""EI and SSDU."""

from spectramr.infrastructure.validation.config_health.results import HealthCheckResult
from spectramr.infrastructure.validation.config_health.support import _arm_paradigm


class SelfSupervisedHealthChecks:
    """EI and SSDU."""

    @staticmethod
    def _complementary_mask_acceleration(config: "TrainingSettings") -> float | None:  # noqa: F821
        """R of a declared ``complementary_rep_masking``, as the transform resolves it.

        Built through the registry so an omitted ``acceleration`` reads the
        transform's own default rather than a copy of it here. ``None`` when the
        transform is not declared.
        """
        from spectramr.data.chain.registry import build_transform

        data = getattr(config, "data", None)
        entries = getattr(getattr(data, "processing", None), "transforms", None) or []
        for entry in entries:
            if getattr(entry, "name", None) == "complementary_rep_masking":
                kwargs = entry.resolved_kwargs()
                return float(build_transform("complementary_rep_masking", **kwargs).acceleration)
        return None

    def check_ei_sensing_margin(self, config: "TrainingSettings") -> HealthCheckResult:  # noqa: F821
        """Equivariant Imaging identifiability gate (Tachella sensing theorems).

        EI learns the null space only when the forward operator A breaks the
        group symmetry — i.e. there must be undersampling. With full sampling
        A = F is invertible/equivariant to the group, the group keeps signal
        inside the measured subspace, and EI adds nothing (the numeric
        ``sensing_margin`` -> 0). This is the static, config-level guard; the
        Tier-2 ``ei_forward_probe`` computes the margin numerically.

        On the M4Raw repetition route the mask is ``complementary_rep_masking``,
        and the schema defaults of ``undersampling``/``compressed_sensing`` are
        not read there; reading them made the gate pass whatever the mask was.
        When that transform is declared, its rate is the only one consulted.
        """
        check_name = "ei_sensing_margin"
        if not self._is_equivariant_imaging_arm(config):
            return HealthCheckResult(
                True,
                check_name,
                "Not an Equivariant Imaging arm — not applicable.",
                "info",
            )
        mask_rate = self._complementary_mask_acceleration(config)
        if mask_rate is not None:
            rates = [mask_rate]
            yaml_keys = ["data.processing.transforms[complementary_rep_masking].acceleration"]
        else:
            physics = getattr(config, "physics", None)
            cs = getattr(physics, "compressed_sensing", None)
            accel = getattr(config, "undersampling", None)
            cs_factor = getattr(cs, "acceleration_factor", None)
            base_accel = getattr(accel, "base_acceleration", None)
            rates = [r for r in (cs_factor, base_accel) if isinstance(r, (int, float))]
            yaml_keys = [
                "physics.compressed_sensing.acceleration_factor",
                "acceleration.base_acceleration",
            ]
        undersampled = any(r > 1.0 for r in rates)
        if undersampled:
            return HealthCheckResult(
                True,
                check_name,
                f"EI arm is undersampled (rates={rates}) — operator breaks the "
                "group symmetry, so EI is identifiable.",
                "info",
                category="equivariant_imaging",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                "Equivariant Imaging arm has no undersampling "
                f"(acceleration rates={rates or 'none'} <= 1). With full sampling "
                "the forward operator is equivariant to the group and EI cannot "
                "recover null-space signal (sensing_margin -> 0): the equivariance "
                "term is a no-op."
            ),
            "error",
            category="equivariant_imaging",
            yaml_keys=yaml_keys,
            fix_hint=(
                "Undersample the acquisition (acceleration > 1) so the "
                "forward operator breaks the chosen group symmetry."
            ),
        )

    def check_ei_robust_key_matches_correction(
        self,
        config: "TrainingSettings",  # noqa: F821
    ) -> HealthCheckResult:
        """The 'robust_ei' key must honour its promise of the noise correction.

        Both ``equivariant_imaging`` and ``robust_ei`` map to the same strategy
        class; the distinguishing signal is ``training_mode``. Selecting
        ``robust_ei`` with ``robust_correction=false`` is a contradiction (a
        registry key that silently does nothing — pitfall #16); reject it.
        """
        check_name = "ei_robust_key_matches_correction"
        training = getattr(config, "training", None)
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        training_mode = declared_strategy_key(config)
        if training_mode != "robust_ei":
            return HealthCheckResult(
                True,
                check_name,
                "training_mode is not 'robust_ei' — not applicable.",
                "info",
            )
        ei = getattr(training, "equivariant_imaging", None)
        robust = bool(getattr(ei, "robust_correction", False))
        if robust:
            return HealthCheckResult(
                True,
                check_name,
                "robust_ei arm has robust_correction=true (key honoured).",
                "info",
                category="equivariant_imaging",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                "training_mode='robust_ei' but equivariant_imaging.robust_correction "
                "is false/missing — the key advertises the nc-χ GSURE correction "
                "but it is off. Set robust_correction=true (and noise_std_estimate), "
                "or use training_mode='equivariant_imaging' for the plain arm."
            ),
            "error",
            category="equivariant_imaging",
            yaml_keys=[
                "training.training_mode",
                "training.equivariant_imaging.robust_correction",
            ],
            fix_hint=(
                "Set training.equivariant_imaging.robust_correction=true and "
                "noise_std_estimate, or switch to training_mode='equivariant_imaging'."
            ),
        )

    @staticmethod
    def _ssdu_block(config: "TrainingSettings"):  # noqa: F821
        """Return the training.ssdu sub-block, or None if not an SSDU arm."""
        training = getattr(config, "training", None)
        ssdu = getattr(training, "ssdu", None)
        if ssdu is not None:
            return ssdu
        strategy_class = str(getattr(training, "strategy_class", "") or "")
        training_mode = _arm_paradigm(config)
        if strategy_class.endswith("ssdu_strategy.SSDUReconstructionStrategy") or training_mode in {
            "ssdu",
            "robust_ssdu",
        }:
            return ssdu  # may be None — caller treats absent block as defaults
        return False  # sentinel: not an SSDU arm

    def check_ssdu_selection_density_range(self, config: "TrainingSettings") -> HealthCheckResult:  # noqa: F821
        """Warn if the SSDU Theta selection density is outside the useful range.

        Yaman et al. and the SSDU literature use a held-out fraction roughly in
        [0.2, 0.5]: too small starves the loss of held-out points; too large
        leaks too much of the acquired signal out of the network input, the chief
        SSDU weakness at high acceleration.
        """
        check_name = "ssdu_selection_density_range"
        block = self._ssdu_block(config)
        if block is False:
            return HealthCheckResult(True, check_name, "Not an SSDU arm — not applicable.", "info")
        theta_fraction = float(getattr(block, "theta_fraction", 0.4))
        if 0.2 <= theta_fraction <= 0.5:
            return HealthCheckResult(
                True,
                check_name,
                f"SSDU theta_fraction={theta_fraction:.3g} is in the useful range [0.2, 0.5].",
                "info",
                category="ssdu",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"SSDU theta_fraction={theta_fraction:.3g} is outside the useful "
                "range [0.2, 0.5]: <0.2 starves the held-out loss, >0.5 leaks too "
                "much acquired signal out of the network input."
            ),
            "warning",
            category="ssdu",
            yaml_keys=["training.ssdu.theta_fraction"],
            fix_hint="Set training.ssdu.theta_fraction in [0.2, 0.5] (0.4 is typical).",
        )

    def check_robust_ssdu_key_matches_correction(
        self,
        config: "TrainingSettings",  # noqa: F821
    ) -> HealthCheckResult:
        """The 'robust_ssdu' key must honour its Noisier2Noise correction.

        Both ``ssdu`` and ``robust_ssdu`` map to the same strategy class; the
        distinguishing signal is ``training_mode``. Selecting ``robust_ssdu`` with
        ``noisier2noise_correction=false`` is a contradiction (a key that silently
        does nothing — pitfall #16).
        """
        check_name = "robust_ssdu_key_matches_correction"
        training = getattr(config, "training", None)
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

        training_mode = declared_strategy_key(config)
        if training_mode != "robust_ssdu":
            return HealthCheckResult(
                True,
                check_name,
                "training_mode is not 'robust_ssdu' — not applicable.",
                "info",
            )
        ssdu = getattr(training, "ssdu", None)
        correction = bool(getattr(ssdu, "noisier2noise_correction", False))
        if correction:
            return HealthCheckResult(
                True,
                check_name,
                "robust_ssdu arm has noisier2noise_correction=true (key honoured).",
                "info",
                category="ssdu",
            )
        return HealthCheckResult(
            False,
            check_name,
            (
                "training_mode='robust_ssdu' but ssdu.noisier2noise_correction is "
                "false/missing — the key advertises the Noisier2Noise correction "
                "but it is off. Set noisier2noise_correction=true (and "
                "noise_std_estimate), or use training_mode='ssdu' for vanilla SSDU."
            ),
            "error",
            category="ssdu",
            yaml_keys=[
                "training.training_mode",
                "training.ssdu.noisier2noise_correction",
            ],
            fix_hint=(
                "Set training.ssdu.noisier2noise_correction=true and "
                "noise_std_estimate, or switch to training_mode='ssdu'."
            ),
        )
