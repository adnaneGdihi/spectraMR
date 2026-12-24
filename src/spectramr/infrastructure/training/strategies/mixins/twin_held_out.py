"""Held-out SEVERITY levels served by scaling the training ``DigitalTwinSimulator``.

Mixed in ahead of ``BaseTrainingStrategy`` by the strategies that corrupt their
validation input with the twin they train on (virtual_fiducial, vf_admm,
distillation). A level scales the axes ``validation.gates.held_out_severity_axes``
declares, or, when it is unset, those of ``LEGACY_SEVERITY_AXES`` the twin reads.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.enums import HeldOutLevelKind, TwinSeverityAxis
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.severity_scaling import (
    LEGACY_SEVERITY_AXES,
    scalable_axes,
    severity_bound_violation,
)
from spectramr.infrastructure.training.utils.held_out_severity import (
    declared_severity_axes,
    held_out_severity_points,
)

__all__ = ["TwinSeverityLevels", "severity_axes", "severity_axes_blocker"]


def severity_axes(sim_cls: type, cfg: Any, config: Any) -> tuple[TwinSeverityAxis, ...]:
    """The axes a level scales: the declared ones, else the legacy axes ``cfg`` enables."""
    declared = declared_severity_axes(config)
    if declared is not None:
        return declared
    live = scalable_axes(sim_cls, cfg)
    return tuple(axis for axis in LEGACY_SEVERITY_AXES if axis in live)


def severity_axes_blocker(sim_cls: type, cfg: Any, config: Any) -> str | None:
    """Why a ``cfg``-built simulator cannot be held at the declared levels and axes, else None."""
    axes = severity_axes(sim_cls, cfg, config)
    if not axes:
        return (
            f"{sim_cls.__name__} built from this config reads none of "
            f"{[str(a) for a in LEGACY_SEVERITY_AXES]} (it reads "
            f"{[str(a) for a in scalable_axes(sim_cls, cfg)]}); declare "
            "validation.gates.held_out_severity_axes"
        )
    levels = held_out_severity_points(config)
    return severity_bound_violation(sim_cls, cfg, axes, max(levels)) if levels else None


#: Severity axis -> the ``data.bart`` flag that makes the batch carry that field measured.
_MEASURED_FIELD_FLAGS = {"b0": "b0_from_echo", "b1": "b1_from_dam"}


def measured_field_blocker(config: Any, axes: tuple[TwinSeverityAxis, ...]) -> str | None:
    """Why a level cannot change a field the batch supplies measured, else None.

    The simulator reads a measured field and never the range a level scales, so every
    held-out score would equal its in-distribution score.
    """
    bart = config.data.bart
    for axis in axes:
        flag = _MEASURED_FIELD_FLAGS.get(str(axis))
        if flag and getattr(bart, flag, False):
            return (
                f"data.bart.{flag} feeds a measured {axis} map, so the simulator never reads the "
                f"{axis} range a held-out level scales and no score could change; drop "
                "validation.gates.held_out_severity_eval or the axis"
            )
    return None


class TwinSeverityLevels:
    """SEVERITY is servable when the twin is enabled and reads every scaled axis in bounds."""

    @classmethod
    def held_out_level_blocker(cls, config: Any, kind: HeldOutLevelKind) -> str | None:
        if kind is not HeldOutLevelKind.SEVERITY:
            return super().held_out_level_blocker(config, kind)  # type: ignore[misc]
        physics = getattr(config, "physics", None)
        twin = getattr(physics, "digital_twin", None)
        if twin is None or not twin.enabled:
            return (
                f"{cls.__name__} scales its digital twin for held-out severity and "
                "physics.digital_twin is disabled"
            )
        return severity_axes_blocker(DigitalTwinSimulator, twin, config)

    def held_out_axes(self) -> tuple[TwinSeverityAxis, ...]:
        config = self.config  # type: ignore[attr-defined]
        return severity_axes(DigitalTwinSimulator, config.physics.digital_twin, config)

    def held_out_level(self, kind: HeldOutLevelKind, level: float) -> Any:
        if kind is not HeldOutLevelKind.SEVERITY:
            return super().held_out_level(kind, level)  # type: ignore[misc]
        return self.simulator.at_severity(  # type: ignore[attr-defined]
            dict.fromkeys(self.held_out_axes(), float(level))
        )
