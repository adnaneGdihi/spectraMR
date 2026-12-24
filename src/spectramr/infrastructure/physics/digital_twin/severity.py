"""Severity schedules and scoped severity overrides of the digital twin."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES, SeverityAxis
from spectramr.infrastructure.physics.digital_twin.levels import (
    _MASK_AXIS_REQUIRED,
    _NATIVE_STAGE_FLAGS,
    known_degradation_axes,
)
from spectramr.infrastructure.physics.digital_twin.undersampling import (
    require_realisable_acceleration,
)
from spectramr.infrastructure.physics.severity import shape_severity_ratio

if TYPE_CHECKING:
    from spectramr.config.schemas.enums import TwinSeverityAxis
    from spectramr.infrastructure.physics.severity_local import LocalSeverity


def _resolve_severity_axes(
    self, settings: Mapping[str, SeverityAxis | Mapping[str, Any]]
) -> dict[str, LocalSeverity]:
    """Validate ``severity_axes`` against what this twin applies and build its resolvers."""
    # Deferred: severity_local imports the registry, whose 2-D kernels import this module.
    from spectramr.infrastructure.physics.severity_local import (
        reject_profile_conflicts,
        resolve_axes,
    )

    parsed = {
        name: s if isinstance(s, SeverityAxis) else SeverityAxis.model_validate(s)
        for name, s in settings.items()
    }
    for name in parsed:
        if parsed[name].n_steps is not None:
            raise ValueError(
                f"severity_axes[{name!r}].n_steps is a Sim2Rank grid size; the twin's "
                "theta is the corruption factor, so n_steps would be unread. Drop it."
            )
    local = resolve_axes(tuple(parsed), parsed)
    if self.scanner_profile is not None:
        for sev in local.values():
            reject_profile_conflicts(sev, self.scanner_profile)
    return local


def severity_axes_provenance(self) -> dict[str, dict[str, object]]:
    """Declared-vs-applied record of every ``severity_axes`` entry; empty without any."""
    return {name: local.provenance() for name, local in self._local.items()}


def _get_effective_cf(self, feat: str, base_cf: float) -> float:
    """Map the diffusion corruption factor onto one degradation's severity.

    Two knobs, with genuinely distinct effects (issue #244):

    * ``progressive_degradations`` — the features **coupled to the diffusion
      schedule**. When the list is non-empty, a feature *absent* from it is
      **static**: it is held at its configured strength (effective cf = 1.0)
      at every timestep instead of ramping with ``base_cf``. An empty list
      means *every* feature is progressive.
    * ``degradation_ranges[feat] = (vmin, vmax)`` — remaps the effective cf
      onto ``[vmin, vmax]``. ``vmin > 0`` is a genuine severity **floor**:
      the degradation never fully vanishes, even at ``cf = 0``.
    """
    if self._isolated_axis is not None and feat != self._isolated_axis:
        return 0.0
    progressive = not self.progressive_degradations or (feat in self.progressive_degradations)
    eff = base_cf if progressive else 1.0
    local = self._local.get(feat)
    if local is not None:
        # The SeverityAxis schedule already shapes the ramp; reshaping or remapping it here
        # would apply a second schedule to the same axis.
        return local.native_theta(eff)
    # Shape the ramp before the range remap. 'linear' returns eff unchanged
    # by early return. A degenerate range (t, t) still pins t under EVERY
    # schedule, since (vmax - vmin) is 0 -- that is what keeps a fitted
    # DegradationChain replaying exactly (see spectramr_io.degradation_chain).
    eff = shape_severity_ratio(
        eff,
        self._schedule_for(feat),
        self.degradation_schedule_power,
    )
    vmin, vmax = self.degradation_ranges.get(feat, (0.0, 1.0))
    return vmin + (vmax - vmin) * eff


def _schedule_for(self, feat: str) -> str:
    """Per-axis ramp shape, falling back to the arm-wide default."""
    return self.degradation_schedules.get(feat, self.degradation_schedule)


def severity_at_timestep(self, axis: str, timestep: int, num_timesteps: int) -> float:
    """Severity of ``axis`` at a diffusion timestep, without a forward pass.

    The counterpart of ``KSpaceAccelerator.get_acceleration_factor(t)``: it
    answers what a timestep-aware training will actually apply, so a ladder
    can be inspected, logged and asserted before any data moves.

    A thin wrapper over ``_get_effective_cf`` on purpose -- a second
    implementation of the ramp is how a scheduled severity and an applied
    one drift apart, which is exactly the divergence #787 had to close
    between a fitted chain and its replay.
    """
    if num_timesteps <= 0:
        raise ValueError(f"num_timesteps must be positive, got {num_timesteps}")
    ratio = 0.0 if num_timesteps == 1 else float(timestep) / (num_timesteps - 1)
    return self._get_effective_cf(axis, ratio)


@contextmanager
def isolated(self, axis: str) -> Iterator[None]:
    """Apply ``axis`` alone, at its usual schedule value, with every other axis at cf 0.

    The per-degradation validation's seam. Listing one axis in ``progressive_degradations``
    does not isolate it: every unlisted axis is then held static at full strength.
    """
    if self._isolated_axis is not None:
        raise ValueError(
            f"isolated({axis!r}): the twin is already isolated to {self._isolated_axis!r}."
        )
    if axis not in known_degradation_axes():
        raise ValueError(
            f"Unknown degradation axis {axis!r}. Valid: {sorted(known_degradation_axes())}"
        )
    flag = _NATIVE_STAGE_FLAGS.get(axis)
    if axis in NATIVE_DEGRADATION_AXES:
        disabled = flag is not None and not getattr(self, flag)
    else:
        disabled = axis not in self._registry_degradations
    if disabled:
        raise ValueError(
            f"isolated({axis!r}): the axis is disabled on this twin "
            f"({flag or 'not listed in progressive_degradations'}), so it would apply nothing."
        )
    previous = self._registry_degradations
    self._isolated_axis = axis
    self._registry_degradations = tuple(a for a in previous if a == axis)
    try:
        yield
    finally:
        self._isolated_axis, self._registry_degradations = None, previous


@contextmanager
def at_acceleration(self, acceleration: float) -> Iterator[None]:
    """Run the twin at ``acceleration`` with undersampling on, then restore it.

    The out-of-distribution readout
    (``strategies.ood_acceleration_readout``) scores the model at rungs the
    arm never trained at. The two attributes are restored in ``finally`` so
    a failing pass cannot leave the twin at the OOD rate, and the mask
    captured during the pass is dropped on exit so no later reader mistakes
    it for the in-distribution one (forward clears it again on entry).
    """
    if acceleration <= 1.0:
        raise ValueError(
            f"at_acceleration({acceleration}) is not an undersampling rate; "
            "an out-of-distribution rung must exceed 1.0."
        )
    if self.undersampling_line_dim is None:
        raise ValueError(_MASK_AXIS_REQUIRED)
    require_realisable_acceleration(
        acceleration,
        self.undersampling_line_count,
        self.center_fraction,
        rung="physics.digital_twin.ood_acceleration_range rung",
    )
    previous = (self.acceleration, self.enable_undersampling)
    self.acceleration = float(acceleration)
    self.enable_undersampling = True
    try:
        yield
    finally:
        self.acceleration, self.enable_undersampling = previous
        self.last_undersampling_mask = None


@contextmanager
def at_severity(self, levels: Mapping[TwinSeverityAxis, float] | float) -> Iterator[None]:
    """Hold the twin at ``levels`` (axis -> multiplier), then restore it.

    The laws live in :mod:`~spectramr.infrastructure.physics.severity_laws`. A bare
    float ``> 1`` is the pre-axis form: it scales motion, B0 and B1 jointly.
    """
    from spectramr.infrastructure.physics.severity_scaling import (
        LEGACY_SEVERITY_AXES,
        scaled,
    )

    if not isinstance(levels, Mapping):
        if levels <= 1.0:
            raise ValueError(
                f"at_severity({levels}) is not beyond the training severity; "
                "a held-out multiplier must exceed 1.0."
            )
        levels = dict.fromkeys(LEGACY_SEVERITY_AXES, float(levels))
    with scaled(self, levels):
        yield
