"""Cascade levels, viz interval."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ValidationCadenceHealthChecks:
    """Cascade levels, viz interval."""

    def check_validation_cascade_levels_in_range(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """For diffusion YAMLs with ``schedule_type='step'``, every cascade
        level the strategy probes at validation MUST appear in
        ``acceleration.acceleration_range``.

        Anchor: experiment_11_kspace_cold_diffusion mosaic triage 2026-05-28.

        The validation cascade in
        ``infrastructure/training/strategies/diffusion.py`` uses
        :meth:`~spectramr.infrastructure.physics.sampling.KSpaceAccelerator.timestep_for_acceleration`
        to pick a timestep for each cascade level. Under ``step``, that
        method raises ``ValueError`` for off-grid values — the strategy
        catches the error and skips the level. That keeps the metrics
        honest but quietly drops columns the YAML's author thought they
        were getting.

        Catching the mismatch at audit time gives the user an actionable
        fix (extend ``acceleration_range`` or change ``schedule_type``)
        before the next training launch.

        The ladder is read from
        :func:`~spectramr.core.cascading_validation.resolve_cascade_levels` --
        the same call the strategy makes -- so this check sees whatever
        ``validation.cascade.levels`` declares. It previously held its own
        ``(2.0, 8.0, 32.0)`` beside a docstring conceding the two "should be
        updated in lockstep", which is the two-owner shape non-negotiable 17
        forbids: a checker that green-lights an ``acceleration_range`` against
        a ladder the strategy no longer runs reports *nothing*, and the symptom
        surfaces as a missing column rather than a failed audit.
        """
        accel = getattr(config, "undersampling", None)
        training = getattr(config, "training", None)
        if accel is None or training is None:
            return HealthCheckResult(
                passed=True,
                check_name="validation_cascade_levels_in_range",
                message="acceleration or training section absent.",
                severity="info",
            )
        diff_cfg = getattr(training, "diffusion", None)
        if diff_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="validation_cascade_levels_in_range",
                message="Not a diffusion paradigm; cascade does not run.",
                severity="info",
            )
        schedule_type = getattr(accel, "schedule_type", None)
        # AccelerationSchedule is an enum — prefer ``.value`` so "step" doesn't
        # get spelled "AccelerationSchedule.STEP" by ``str(...)``.
        sched_str = getattr(schedule_type, "value", schedule_type)
        if str(sched_str or "").lower() != "step":
            return HealthCheckResult(
                passed=True,
                check_name="validation_cascade_levels_in_range",
                message=f"schedule_type={sched_str!r} has a closed-form inverse; cascade is honest.",
                severity="info",
            )
        accel_range = getattr(accel, "acceleration_range", None)
        if not isinstance(accel_range, list) or not accel_range:
            return HealthCheckResult(
                passed=True,
                check_name="validation_cascade_levels_in_range",
                message="schedule_type='step' without explicit acceleration_range — binary fallback applies.",
                severity="info",
            )
        from spectramr.core.cascading_validation import resolve_cascade_levels

        try:
            cascade_levels = resolve_cascade_levels(getattr(config, "validation", None))
        except ValueError as exc:
            # An illegal ladder is the schema's error to raise, and it does.
            # Reaching here means the config was built around the schema, so
            # SAY the ladder is unreadable rather than falling back to the
            # default and checking a ladder this run will never evaluate
            # (non-negotiable 3).
            return HealthCheckResult(
                passed=False,
                check_name="validation_cascade_levels_in_range",
                message=f"validation.cascade.levels is not a legal ladder: {exc}",
                severity="warning",
                category="physics_contract",
                yaml_keys=["validation.cascade.levels"],
            )
        missing = [
            r for r in cascade_levels if not any(abs(float(x) - r) < 1e-6 for x in accel_range)
        ]
        if not missing:
            return HealthCheckResult(
                passed=True,
                check_name="validation_cascade_levels_in_range",
                message=f"all cascade levels {list(cascade_levels)} present in acceleration_range.",
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="validation_cascade_levels_in_range",
            message=(
                f"schedule_type='step' but cascade levels {missing} are "
                f"not in acceleration.acceleration_range={accel_range}. "
                "The diffusion strategy will skip those validation levels "
                f"(see TODO/audit/smoke_audit_20260528.md), so "
                f"val_*_<R>x columns for {missing} will never appear."
            ),
            severity="warning",
            category="physics_contract",
            yaml_keys=[
                "acceleration.schedule_type",
                "acceleration.acceleration_range",
            ],
            fix_hint=(
                "Either extend acceleration_range to include "
                f"{missing}, or switch schedule_type to a continuous "
                "schedule (linear/power_law/exponential) where every "
                "cascade level has an honest timestep inverse."
            ),
        )

    # ─────────────────────────────────────────────────────────────── #
    # F2 / 2026-05-17 round 6 — visualization-emission audit
    #
    # 147 experiments PASSED their smoke run but emitted ZERO validation
    # images in 2026-05-16 (E2/F2 in the audit doc). Root-cause analysis
    # in rounds 1-2 identified at least three distinct sub-causes; the
    # cleanest audit-time gate flags the YAML-level pattern:
    #
    #     logging.enable_viz: true
    #     logging.save_validation_images: true     # (or unset → default true)
    #     validation.visualization_interval > training.max_iterations
    #
    # When the interval exceeds max_iterations, the val loop never
    # reaches a "save" tick — the toggle is on but no images ever land
    # on disk. The smoke wrapper overrides ``visualization_interval=
    # ${TRAIN_ITERS}`` at runtime, so the audit-time YAML view masks the
    # bug for smoke runs but a real training launch is silently broken.
    #
    # Audit anchor: TODO/audit/smoke_audit_20260516.md §F2.
    # ─────────────────────────────────────────────────────────────── #

    def check_visualization_interval_reachable(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """``validation.visualization_interval`` must be ≤ ``training.max_iterations``.

        Otherwise the training loop terminates before any visualization
        tick fires and validation PNGs are never saved, even with
        ``enable_viz: true``. This is the silent regression that
        produced 147 experiments with PASS + zero PNGs in the
        2026-05-16 smoke run.
        """
        check_name = "visualization_interval_reachable"
        logging_cfg = getattr(config, "logging", None)
        validation = getattr(config, "validation", None)
        training = getattr(config, "training", None)
        if logging_cfg is None or validation is None or training is None:
            return HealthCheckResult(
                True,
                check_name,
                "missing one of logging/validation/training blocks",
                "info",
            )
        enable_viz = getattr(logging_cfg, "enable_viz", None)
        save_val_imgs = logging_cfg.images.save_validation if logging_cfg else None
        # save_validation_images defaults to True at schema layer
        # (src/config/schemas/logging.py:169-172). Treat None as True.
        if save_val_imgs is None:
            save_val_imgs = True
        if not (enable_viz and save_val_imgs):
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"viz disabled: enable_viz={enable_viz}, "
                    f"save_validation_images={save_val_imgs} — "
                    f"interval-reachability check moot."
                ),
                "info",
            )
        viz_interval = validation.visualization.interval if validation else None
        max_iter = getattr(training, "max_iterations", None)
        if viz_interval is None or max_iter is None:
            return HealthCheckResult(
                True,
                check_name,
                "visualization_interval or max_iterations unset — defer",
                "info",
            )
        try:
            viz_i = int(viz_interval)
            max_i = int(max_iter)
        except (TypeError, ValueError):
            return HealthCheckResult(
                True,
                check_name,
                "non-numeric viz interval / max_iterations — defer",
                "info",
            )
        if viz_i > max_i:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"validation.visualization_interval={viz_i} > "
                    f"training.max_iterations={max_i}. The training "
                    f"loop will terminate before any viz tick fires, "
                    f"and validation PNGs will NEVER be saved despite "
                    f"enable_viz=true. (This is the silent regression "
                    f"that produced 147 PASS-with-no-images "
                    f"experiments in the 2026-05-16 smoke run.) The "
                    f"smoke wrapper overrides "
                    f"visualization_interval=TRAIN_ITERS at runtime, "
                    f"so the regression is masked under smoke but real "
                    f"training is silently broken."
                ),
                "warning",
                category="viz_interval_unreachable",
                yaml_keys=[
                    "validation.visualization_interval",
                    "training.max_iterations",
                ],
                fix_hint=(
                    "Set validation.visualization_interval to a value "
                    "≤ training.max_iterations (typically max_iter/10 "
                    "or max_iter/20 for ~10-20 validation snapshots)."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            (
                f"validation.visualization_interval={viz_i} ≤ "
                f"training.max_iterations={max_i} — viz ticks will fire."
            ),
            "info",
        )
