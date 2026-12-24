"""Timestep keys and buckets."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class TimestepHealthChecks:
    """Timestep keys and buckets."""

    def check_timesteps_vs_step_buckets(self, config: TrainingSettings) -> HealthCheckResult:
        """Warn when ``training.diffusion.timesteps`` heavily over-samples
        the discrete ``acceleration.acceleration_range`` buckets.

        Anchor: experiment_11_kspace_cold_diffusion mosaic triage 2026-05-28.

        For ``schedule_type=step`` with N buckets, each bucket spans
        ``timesteps/N`` distinct t values but produces the SAME mask
        within the bucket (because the step schedule snaps to the
        bucket-index acceleration). With 1000 timesteps and 7 buckets
        the model sees 143 different t values per bucket but only 7
        unique masks — the time embedding sees 1000 distinct codes
        while the mask only has 7 states. For cold diffusion (where
        the mask IS the corruption operator) this is mostly
        capacity-wasteful, not incorrect. Worth flagging at audit time
        because the user can either (a) reduce ``timesteps`` to ≈ N,
        or (b) switch to a continuous schedule so every timestep
        carries new information.
        """
        accel = getattr(config, "undersampling", None)
        training = getattr(config, "training", None)
        if accel is None or training is None:
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message="acceleration or training section absent.",
                severity="info",
            )
        diff_cfg = getattr(training, "diffusion", None)
        if diff_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message="Not a diffusion paradigm.",
                severity="info",
            )
        schedule_type = getattr(accel, "schedule_type", None)
        sched_str = str(getattr(schedule_type, "value", schedule_type) or "").lower()
        if sched_str != "step":
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message=f"schedule_type={sched_str!r} is continuous; every timestep carries new info.",
                severity="info",
            )
        accel_range = getattr(accel, "acceleration_range", None)
        if not isinstance(accel_range, list) or len(accel_range) < 2:
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message="schedule_type='step' without an explicit range; binary fallback applies.",
                severity="info",
            )
        timesteps = getattr(diff_cfg, "timesteps", None)
        if timesteps is None:
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message="diffusion.timesteps unset; skipping.",
                severity="info",
            )
        n_buckets = len(accel_range)
        ratio = timesteps / max(1, n_buckets)
        # >10× over-sampling is wasteful enough to flag; <2× is fine  # noqa: RUF003
        # (cold diffusion still benefits from time-embedding gradient flow).
        if ratio <= 10.0:
            return HealthCheckResult(
                passed=True,
                check_name="timesteps_vs_step_buckets",
                message=(
                    f"timesteps={timesteps} / {n_buckets} buckets = {ratio:.1f}× (acceptable)."  # noqa: RUF001
                ),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="timesteps_vs_step_buckets",
            message=(
                f"diffusion.timesteps={timesteps} oversamples the "
                f"{n_buckets}-bucket step schedule by {ratio:.0f}× — "  # noqa: RUF001
                f"the model sees {timesteps} distinct time codes but the "
                f"mask only has {n_buckets} states (all timesteps in a "
                f"bucket share the same mask). Time-embedding capacity "
                f"is largely wasted."
            ),
            severity="warning",
            category="physics_contract",
            yaml_keys=[
                "training.diffusion.timesteps",
                "acceleration.schedule_type",
                "acceleration.acceleration_range",
            ],
            fix_hint=(
                f"Either set timesteps ≈ {n_buckets * 4} (a small "
                "multiple of the bucket count) or switch schedule_type "
                "to linear/power_law so every timestep gets a unique R."
            ),
        )

    def check_time_keys_within_num_timesteps(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject diffusion configs whose t-valued keys exceed ``num_timesteps``.

        Anchor: experiment_11_kspace_cold_diffusion mosaic triage 2026-05-28.

        Three keys carry diffusion-timestep semantics (values in
        ``[0, T)``) but live OUTSIDE the ``training.diffusion`` block:

        * ``training.curriculum_start_timestep`` — initial cap on the
          training-time timestep sampler. ``current_max = min(T,
          start_t + iter * rate)`` (diffusion.py:432-435) — when
          ``start_t > T`` the curriculum saturates from iter 0.
        * ``training.sampling_steps`` and
          ``training.diffusion.sampling_steps`` — the reverse-diffusion
          inference stride. ``cold_diffusion.py:570`` sets
          ``scheduler.set_timesteps(sampling_steps)``; values above
          ``T`` walk past the schedule's terminal index and either
          crash or silently clip.
        * ``model.model_kwargs.timesteps`` — the time-embedding's
          ``max_timesteps`` (``kspace_cold_diffusion_generator.py:2369``).
          A mismatch with ``training.diffusion.timesteps`` collapses
          all sampled timesteps into a tiny embedding region.

        The audit asserts every one of these is consistent with the
        canonical ``training.diffusion.timesteps`` value.
        """
        training = getattr(config, "training", None)
        if training is None:
            return HealthCheckResult(
                passed=True,
                check_name="time_keys_within_num_timesteps",
                message="training section absent.",
                severity="info",
            )
        diff_cfg = getattr(training, "diffusion", None)
        if diff_cfg is None:
            return HealthCheckResult(
                passed=True,
                check_name="time_keys_within_num_timesteps",
                message="Not a diffusion paradigm.",
                severity="info",
            )
        T = getattr(diff_cfg, "timesteps", None)
        if T is None:
            return HealthCheckResult(
                passed=True,
                check_name="time_keys_within_num_timesteps",
                message="training.diffusion.timesteps unset; skipping.",
                severity="info",
            )

        problems: list[str] = []
        # 1. curriculum_start_timestep < T
        start_t = getattr(training, "curriculum_start_timestep", None)
        if start_t is not None and int(start_t) >= int(T):
            problems.append(
                f"training.curriculum_start_timestep={start_t} >= "
                f"training.diffusion.timesteps={T} — curriculum "
                "saturates at the first iteration."
            )

        # 2. training.sampling_steps (legacy top-level) <= T
        top_ss = getattr(training, "sampling_steps", None)
        if top_ss is not None and int(top_ss) > int(T):
            problems.append(
                f"training.sampling_steps={top_ss} > timesteps={T} — "
                "reverse-diffusion stride walks past terminal index."
            )

        # 3. training.diffusion.sampling_steps <= T
        diff_ss = getattr(diff_cfg, "sampling_steps", None)
        if diff_ss is not None and int(diff_ss) > int(T):
            problems.append(
                f"training.diffusion.sampling_steps={diff_ss} > "
                f"timesteps={T} — reverse-diffusion stride walks past "
                "terminal index."
            )

        # 4. Both model_kwargs spellings of the horizon == T, as the builder refuses either (#2468).
        model = getattr(config, "model", None)
        if model is not None:
            mkw = dict(getattr(model, "model_kwargs", {}) or {})
            for key in ("timesteps", "num_timesteps"):
                model_t = mkw.get(key)
                if model_t is not None and int(model_t) != int(T):
                    problems.append(
                        f"model.model_kwargs.{key}={model_t} != "
                        f"training.diffusion.timesteps={T} — the time-"
                        "embedding's max_timesteps mismatch collapses all "
                        "actually-used timesteps into a tiny embedding band."
                    )

        if not problems:
            return HealthCheckResult(
                passed=True,
                check_name="time_keys_within_num_timesteps",
                message=(f"all t-valued keys consistent with training.diffusion.timesteps={T}."),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="time_keys_within_num_timesteps",
            message=" / ".join(problems),
            severity="error",
            category="physics_contract",
            yaml_keys=[
                "training.diffusion.timesteps",
                "training.curriculum_start_timestep",
                "training.sampling_steps",
                "training.diffusion.sampling_steps",
                "model.model_kwargs.timesteps",
                "model.model_kwargs.num_timesteps",
            ],
            fix_hint=(
                f"Make every t-valued key respect "
                f"training.diffusion.timesteps={T}: "
                f"curriculum_start_timestep ≤ {max(0, int(T) - 1)}, "
                f"sampling_steps ≤ {T}, model.model_kwargs.timesteps == {T}."
            ),
        )
