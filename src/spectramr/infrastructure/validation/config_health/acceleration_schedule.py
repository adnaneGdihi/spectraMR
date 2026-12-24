"""Acceleration schedule/consistency/bounds/adaptive."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class AccelerationScheduleHealthChecks:
    """Acceleration schedule/consistency/bounds/adaptive."""

    def check_acceleration_schedule_steps_match_diffusion(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Reject ``acceleration.schedule_steps`` ≠ ``training.diffusion.timesteps``.

        The acceleration schedule covers t∈[0, schedule_steps); the diffusion
        process runs t∈[0, training.diffusion.timesteps). When the two
        disagree, the schedule either truncates early (sticks at max for
        most of training) or never reaches its configured tail. Both
        ruin the curriculum. Found 3 instances on first survey of the
        repo (dummy_kspace_cold_diffusion ×2, experiment_134).
        """  # noqa: RUF002
        accel = getattr(config, "undersampling", None)
        training = getattr(config, "training", None)
        if accel is None or training is None:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message="acceleration or training section absent.",
                severity="info",
            )
        diff_cfg = getattr(training, "diffusion", None)
        if diff_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message="Not a diffusion paradigm.",
                severity="info",
            )
        if getattr(accel, "declares_no_acceleration", False):
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message="undersampling declares no acceleration (base and max 1.0): no mask schedule.",
                severity="info",
            )
        # `num_timesteps` fallbacks removed: no schema carries that field on
        # either receiver (the diffusion spelling folds to `timesteps`, and
        # `AccelerationConfigSchema` has only `schedule_steps`), so both halves
        # were dead. Unlike the two sites this change repairs, these read the
        # canonical name FIRST and were therefore correct all along.
        diff_steps = getattr(diff_cfg, "timesteps", None)
        accel_steps = getattr(accel, "schedule_steps", None)
        if diff_steps is None or accel_steps is None:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message="Either diffusion.timesteps or acceleration.schedule_steps unset; skipping.",
                severity="info",
            )
        # Fire when AT LEAST ONE of the two fields is user-declared.
        # Rationale (audit anchor TODO/audit/smoke_audit_20260516.md F3):
        # The pre-2026-05-17 gate required BOTH to be user-set, which
        # suppressed exactly the failure mode that produced 60 runtime
        # ERROR-level hits in the 2026-05-16 smoke log — YAMLs that
        # declare ``training.diffusion.timesteps`` and leave
        # ``schedule_steps`` at the schema default of 10000. The runtime
        # then notices the mismatch and aborts. Hoisting the check to
        # audit-time per CLAUDE.md pitfall #10 (warnings/runtime gates
        # masquerading as silent regressions) costs no false positives
        # because: (a) non-diffusion paradigms have ``training.diffusion
        # is None`` and were already skipped above; (b) when neither
        # field is user-set there's nothing to validate.
        try:
            accel_set = getattr(accel, "model_fields_set", set())
            diff_set = getattr(diff_cfg, "model_fields_set", set())
        except Exception:
            accel_set = set()
            diff_set = set()
        schedule_user_set = "schedule_steps" in accel_set
        timesteps_user_set = "timesteps" in diff_set or "num_timesteps" in diff_set
        if not (schedule_user_set or timesteps_user_set):
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message=(
                    "Neither schedule_steps nor diffusion.timesteps "
                    "user-declared; nothing to enforce."
                ),
                severity="info",
            )
        if diff_steps == accel_steps:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_schedule_steps_match",
                message=f"diffusion.timesteps={diff_steps} matches acceleration.schedule_steps.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="acceleration_schedule_steps_match",
            message=(
                f"training.diffusion.timesteps={diff_steps} but "
                f"acceleration.schedule_steps={accel_steps}. The schedule will "
                "either saturate at max for most timesteps (if accel < diff) "
                "or never reach its tail (if accel > diff)."
            ),
            severity="error",
            category="physics_contract",
            yaml_keys=[
                "training.diffusion.timesteps",
                "acceleration.schedule_steps",
            ],
            fix_hint=f"Set both to the same value (typically {diff_steps}).",
        )

    def check_acceleration_consistency(self, config: TrainingSettings) -> HealthCheckResult:
        """Sanity-check the ``acceleration:`` block.

        Detected real bugs:
          - base_acceleration > max_acceleration (range collapses to empty).
          - center_fraction outside the supported [0.01, 0.5] band → silently
            either samples too few low-frequency lines (under) or so many
            that "acceleration" loses meaning (over). The 0.01 floor (not 0.04)
            is intentional: high-acceleration arms legitimately use ~0.03.
        """
        accel = getattr(config, "undersampling", None)
        if accel is None:
            return HealthCheckResult(
                passed=True,
                check_name="acceleration_consistency",
                message="No acceleration section.",
                severity="info",
            )
        base = getattr(accel, "base_acceleration", None)
        max_ = getattr(accel, "max_acceleration", None)
        cf = getattr(accel, "center_fraction", None)
        problems: list[str] = []
        if base is not None and max_ is not None and base > max_:
            problems.append(f"base_acceleration={base} > max_acceleration={max_} (empty schedule)")
        if cf is not None and (cf < 0.01 or cf > 0.5):
            problems.append(f"center_fraction={cf} outside the supported [0.01, 0.5] band")
        if problems:
            return HealthCheckResult(
                passed=False,
                check_name="acceleration_consistency",
                message="; ".join(problems),
                severity="error",
                category="physics_contract",
                yaml_keys=[
                    "acceleration.base_acceleration",
                    "acceleration.max_acceleration",
                    "acceleration.center_fraction",
                ],
                fix_hint=(
                    "base_acceleration ≤ max_acceleration; "
                    "0.01 ≤ center_fraction ≤ 0.5 (high-R arms legitimately use "
                    "~0.03; 0.08 is typical at R≈4)."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="acceleration_consistency",
            message="acceleration block consistent.",
            severity="info",
        )

    # ──────────────────────────────────────────────────────────────────
    # Phase 11 (2026-05-05 round 2): Schema cross-field validators that
    # were missing from the Pydantic models. See
    # docs/audits/2026-05-05-silent-correctness-audit.md §S.
    # ──────────────────────────────────────────────────────────────────

    def check_acceleration_bounds(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Reject ``base_acceleration > max_acceleration``.

        The acceleration schedule interpolates between
        ``base_acceleration`` and ``max_acceleration``; an inverted
        range silently flips the sign of the schedule slope. The
        Pydantic schema validates each field independently but never
        compares them.
        """
        check_name = "acceleration_bounds"
        accel = getattr(config, "undersampling", None)
        if accel is None:
            return HealthCheckResult(True, check_name, "no acceleration block", "info")
        base = getattr(accel, "base_acceleration", None)
        mx = getattr(accel, "max_acceleration", None)
        if base is None or mx is None:
            return HealthCheckResult(
                True,
                check_name,
                "base or max acceleration not set",
                "info",
            )
        try:
            base_f, mx_f = float(base), float(mx)
        except (TypeError, ValueError):
            return HealthCheckResult(True, check_name, "non-numeric values", "info")
        if base_f > mx_f:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"acceleration.base_acceleration={base_f} > "
                    f"acceleration.max_acceleration={mx_f}: the schedule slope "
                    "is silently inverted (interpolation goes from base→max)."
                ),
                "error",
                category="acceleration_bounds",
                yaml_keys=[
                    "acceleration.base_acceleration",
                    "acceleration.max_acceleration",
                ],
                fix_hint=("Swap the values, or set max_acceleration >= base_acceleration."),
            )
        return HealthCheckResult(
            True,
            check_name,
            "acceleration bounds are consistent",
            "info",
        )

    def check_acceleration_adaptive_target_rate_consistent(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Adaptive-mask target_rate should match base_acceleration.

        Either budget convention is consistent: the nominal ``1/R``, or the
        fraction a fixed mask at ``R`` realises with its ACS band,
        ``cf + (1 - cf)/R`` (the matched budget against a fixed-mask control).
        """
        check_name = "adaptive_target_rate_consistent"
        accel = getattr(config, "undersampling", None)
        adaptive = getattr(accel, "adaptive", None) if accel else None
        if adaptive is None or not getattr(adaptive, "enabled", False):
            return HealthCheckResult(True, check_name, "adaptive mask disabled.", "info")
        target = getattr(adaptive, "target_rate", 0.125)
        base = getattr(accel, "base_acceleration", 8.0)
        center_fraction = getattr(accel, "center_fraction", 0.0) or 0.0
        nominal = 1.0 / max(base, 1e-9)
        with_acs = center_fraction + (1.0 - center_fraction) * nominal
        if not nominal - 0.05 <= target <= with_acs + 0.05:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"acceleration.adaptive.target_rate={target} disagrees with "
                    f"base_acceleration={base} (expected target_rate between "
                    f"{nominal:.3f} and {with_acs:.3f} with center_fraction="
                    f"{center_fraction}). "
                    f"The density penalty will pull toward an inconsistent budget."
                ),
                "warning",
                category="mask_budget_mismatch",
                yaml_keys=[
                    "acceleration.adaptive.target_rate",
                    "acceleration.base_acceleration",
                ],
            )
        return HealthCheckResult(True, check_name, "target_rate is consistent.", "info")
