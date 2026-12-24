"""The schedule-aware inverse of the acceleration ramp."""

import math

from .schedule import _EXPONENTIAL_RATE, _SUPPORTED_SCHEDULES


def timestep_for_acceleration(self, acceleration: float) -> int:
    """Inverse of :meth:`get_acceleration_factor`.

    Returns the timestep ``t`` whose mask realises the requested
    ``acceleration`` under the *currently configured* schedule. This is the
    SSOT for any caller that needs "give me a mask at R=X" — notably the
    validation cascade in
    ``infrastructure/training/strategies/diffusion.py`` — so the
    forward schedule (``get_acceleration_factor``) and the reverse
    request (this method) always agree.

    Why it matters: the cascade used to hard-code
    ``t = T*(R - base)/(max - base)`` (a linear inverse). When the YAML
    declared ``schedule_type: step`` with a non-uniform
    ``acceleration_range`` the cascade still picked linear timesteps —
    ``R=8`` resolved to ``t=200``, which the step schedule then
    decoded as ``R=4``. Routing through this method keeps the two
    sides of the schedule honest.

    Step schedule semantics:
        - When ``acceleration_range`` is explicit, ``acceleration`` MUST
          appear in it (within ``1e-6`` tolerance). Otherwise a
          ``ValueError`` is raised — the step schedule has no
          well-defined inverse for off-grid values, and silently
          snapping to the nearest bucket is exactly the failure mode
          this method exists to prevent.
        - Without an explicit range, the binary step inverse returns 0
          for ``acceleration ≤ base`` and ``T-1`` for everything
          above (matching the binary forward at the ``ratio=0.5``
          boundary).

    Continuous schedules invert in closed form: ``power_law`` and
    ``polynomial`` (which share the ``ratio ** schedule_power`` curve) by
    the reciprocal power, ``exponential`` by log, ``linear`` by identity.

    Args:
        acceleration: Desired acceleration factor.

    Returns:
        Integer timestep in ``[0, num_timesteps - 1]`` such that
        ``get_acceleration_factor(t) ≈ acceleration`` under the
        current ``acceleration_schedule``.

    Raises:
        ValueError: If the schedule cannot represent ``acceleration``
            (e.g. step schedule with an off-grid value).
    """
    if self.num_timesteps <= 1:
        return 0

    base = getattr(self, "base_acceleration", 1.0)
    T_minus_1 = self.num_timesteps - 1  # noqa: N806

    if self.acceleration_schedule == "step":
        range_is_explicit = getattr(self, "_acceleration_range_explicit", False)
        if (
            range_is_explicit
            and hasattr(self, "acceleration_range")
            and isinstance(self.acceleration_range, list)
            and len(self.acceleration_range) > 0
        ):
            steps = len(self.acceleration_range)
            for idx, r in enumerate(self.acceleration_range):
                if abs(float(r) - float(acceleration)) < 1e-6:
                    # Pick the centre of bucket idx so a single-int
                    # round-trip lands inside the same bucket even if
                    # ``ratio * steps`` rounds down at the boundary.
                    ratio = (idx + 0.5) / steps
                    timestep = int(round(ratio * T_minus_1))  # noqa: RUF046
                    # Being IN the declared list is not the same as being
                    # REALISED by the schedule. The forward
                    # index is ``min(int(t/(T-1) * steps), steps - 1)``, so
                    # when ``steps > num_timesteps`` it cannot take every
                    # value: entries are skipped, and a request for a skipped
                    # rung would otherwise return a timestep that decodes to
                    # a DIFFERENT rung. Silently snapping to a neighbouring
                    # bucket is precisely the failure this method exists to
                    # prevent, so re-ask the forward schedule and refuse if
                    # it disagrees.
                    realised = self.get_acceleration_factor(timestep)
                    if abs(float(realised) - float(acceleration)) > 1e-6:
                        raise ValueError(
                            f"timestep_for_acceleration: R={acceleration!r} "
                            f"is declared in acceleration_range (index "
                            f"{idx} of {steps}) but is realised at NO "
                            f"timestep: t={timestep} decodes to "
                            f"R={realised!r}. With schedule_type='step' the "
                            f"forward index is min(int(ratio * "
                            f"{steps}), {steps - 1}), which skips entries "
                            f"whenever len(acceleration_range) ({steps}) "
                            f"exceeds num_timesteps "
                            f"({self.num_timesteps}). Declare one rung per "
                            f"timestep (or fewer) so every declared level "
                            f"is reachable."
                        )
                    return timestep
            raise ValueError(
                f"timestep_for_acceleration: schedule_type='step' with "
                f"acceleration_range={self.acceleration_range!r} cannot "
                f"represent R={acceleration!r} (must be one of the "
                f"declared bucket values within 1e-6 tolerance)."
            )
        # Binary fallback: anything > base lands in the upper bucket.
        if acceleration <= base + 1e-6:
            return 0
        return T_minus_1

    # Continuous schedules invert via _normalized_progress.
    span = max(0.0, self.max_acceleration - base)
    if span <= 0.0:
        return 0
    progress = max(0.0, min(1.0, (float(acceleration) - base) / span))

    # Exhaustive, and mirroring `_normalized_progress` branch for branch: an
    # inverse that falls through to linear for a name the forward ramp shapes
    # is exactly the desynchronisation this method exists to prevent -- it is
    # how `polynomial` inverted as linear while ramping as a power.
    if self.acceleration_schedule in ("power_law", "polynomial"):
        power = max(1e-6, float(self.schedule_power))
        ratio = progress ** (1.0 / power)
    elif self.acceleration_schedule == "exponential":
        # progress = (e^{k*ratio} - 1) / (e^k - 1)
        #   →  ratio = log(1 + progress * (e^k - 1)) / k
        ratio = math.log(1.0 + progress * (math.exp(_EXPONENTIAL_RATE) - 1.0)) / _EXPONENTIAL_RATE
    elif self.acceleration_schedule == "linear":
        ratio = progress
    else:
        # `step` returned above; anything else was rejected at construction.
        msg = (
            f"unknown acceleration_schedule {self.acceleration_schedule!r}. "
            f"Supported: {', '.join(sorted(_SUPPORTED_SCHEDULES))}."
        )
        raise ValueError(msg)

    return int(round(ratio * T_minus_1))  # noqa: RUF046
