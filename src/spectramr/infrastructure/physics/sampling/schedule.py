"""Acceleration-schedule vocabulary shared by the forward ramp and its inverse."""

import math

#: Rate constant of the ``exponential`` acceleration ramp.
#:
#: Named because it is consumed in BOTH directions -- the forward ramp
#: (:meth:`KSpaceAccelerator._normalized_progress`) and its inverse
#: (:meth:`KSpaceAccelerator.timestep_for_acceleration`) -- and a literal that
#: drifts between the two silently breaks the round-trip the inverse exists to
#: guarantee. ``infrastructure/physics/severity.py`` mirrors the same value on
#: purpose, so an arm that ramps undersampling and degradation severity together
#: gets comparable curves.
_EXPONENTIAL_RATE = 5.0

#: The acceleration schedules this module implements -- the SSOT that
#: ``_normalized_progress`` and ``timestep_for_acceleration`` both dispatch over.
#:
#: Deliberately a literal rather than ``{s.value for s in AccelerationSchedule}``:
#: ``infrastructure/`` must not import ``config/`` schemas, and more importantly a
#: derived set would make a newly-added enum member *look* supported while no
#: branch computed its curve. Adding a member to the enum should break this
#: module until a curve is written for it -- that is the whole point of #789.
_SUPPORTED_SCHEDULES: frozenset[str] = frozenset(
    {"linear", "polynomial", "exponential", "step", "power_law"}
)


def _schedule_name(schedule: object) -> str:
    """Normalise a schedule to its plain string value.

    ``AccelerationSchedule`` is a ``(str, Enum)``, not a ``StrEnum``, so
    ``str(AccelerationSchedule.STEP)`` is ``'AccelerationSchedule.STEP'`` while
    ``AccelerationSchedule.STEP == 'step'`` is ``True``. Code that compares with
    ``==`` is fine and code that goes through ``str()`` is not --
    ``models/diffusion/kspace_process.py`` does the latter. Normalising once at
    construction means neither spelling can reach a comparison.
    """
    return str(getattr(schedule, "value", schedule))


def _clamp_timestep(self, timestep: int) -> int:
    if self.num_timesteps <= 1:
        return 0
    return max(0, min(int(timestep), self.num_timesteps - 1))


def _normalized_progress(self, timestep: int) -> float:
    """Shape ``t / (T - 1)`` into normalised progress under the declared schedule.

    The dispatch is EXHAUSTIVE over ``_SUPPORTED_SCHEDULES`` and raises on
    anything else. It used to handle two names and let the rest fall through
    to ``return ratio``, which made ``polynomial`` a byte-identical alias of
    ``linear`` on all 19 registered accelerators while ``schedule_power`` --
    documented as "power parameter for the *polynomial* schedule" -- was the
    one knob it never read (#789). The undersampling ladder is the training
    curriculum for every timestep-conditioned k-space diffusion arm, so that
    was a declared curriculum silently replaced by a different one.

    Two of the five schedules return the raw ratio, and both do so
    deliberately -- they are explicit branches, not the old fall-through:

    * ``linear`` is the identity by definition.
    * ``step`` returns the ratio UNSHAPED because its consumer treats it as a
      ladder *index*, not an interpolation weight:
      ``get_acceleration_factor`` computes ``int(ratio * len(range))``.
      Shaping it here would warp which rung each timestep lands on.

    ``polynomial`` is ``ratio ** schedule_power`` -- the same curve as
    ``power_law``, which is what the name and ``schedule_power``'s own
    description imply, and what the sibling ramp
    :func:`~spectramr.infrastructure.physics.severity.shape_severity_ratio`
    has always computed for it. The two ramps disagreed until this change;
    severity's was the correct reading.

    Args:
        timestep: Diffusion timestep, clamped into ``[0, T - 1]``.

    Returns:
        Normalised progress in ``[0, 1]``: 0 at ``t=0``, 1 at ``t=T-1``.

    Raises:
        ValueError: If ``acceleration_schedule`` is not a supported name.
    """
    if self.num_timesteps <= 1:
        return 1.0
    clamped = self._clamp_timestep(timestep)
    ratio = float(clamped) / float(self.num_timesteps - 1)

    schedule = self.acceleration_schedule
    if schedule in ("linear", "step"):
        return ratio
    if schedule in ("power_law", "polynomial"):
        return ratio**self.schedule_power
    if schedule == "exponential":
        return (math.exp(ratio * _EXPONENTIAL_RATE) - 1.0) / (math.exp(_EXPONENTIAL_RATE) - 1.0)
    msg = (
        f"unknown acceleration_schedule {schedule!r}. "
        f"Supported: {', '.join(sorted(_SUPPORTED_SCHEDULES))}."
    )
    raise ValueError(msg)


def get_acceleration_factor(self, timestep: int) -> float:
    """Get acceleration factor for given timestep.

    Args:
        timestep: Current diffusion timestep

    Returns:
        Acceleration factor (higher = more undersampling): ``base`` at
        ``t=0`` and ``max_acceleration`` at ``t=T-1``, the last timestep.
    """
    # ratio goes from 0 (t=0) to 1 (t=T-1)
    ratio = self._normalized_progress(timestep)

    base = getattr(self, "base_acceleration", 1.0)

    if self.acceleration_schedule == "step":
        # Use the explicit `acceleration_range` only if the user
        # actually declared it. The base-class auto-default
        # [1.0, max] would otherwise silently override
        # base_acceleration here.
        range_is_explicit = getattr(self, "_acceleration_range_explicit", False)
        if (
            range_is_explicit
            and hasattr(self, "acceleration_range")
            and isinstance(self.acceleration_range, list)
            and len(self.acceleration_range) > 0
        ):
            steps = len(self.acceleration_range)
            # ratio is exactly 1 at t=T-1, so idx would be `steps` without `min`
            idx = min(int(ratio * steps), steps - 1)
            return float(self.acceleration_range[idx])
        else:
            return base if ratio < 0.5 else self.max_acceleration

    span = max(0.0, self.max_acceleration - base)
    return base + ratio * span


def _target_sampling_fraction(self, timestep: int) -> float:
    acceleration = max(1.0, self.get_acceleration_factor(timestep))
    # 1.0 at t=0 (R=1) down to 1/max_acceleration at t=T-1.
    return 1.0 / acceleration
