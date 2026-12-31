"""Per-degradation severity ranges in physical units (the user-facing schema).

Each entry gives one registered degradation its own ramp: the physical value at
local ``theta = 0`` (``start``) and at ``theta = 1`` (``end``), the schedule between
them, and optionally its own step count. Only what needs no registry is checked
here; whether the range is physically valid for that degradation is decided by
:class:`~spectramr.infrastructure.physics.severity_local.LocalSeverity`, which owns
the declared spec.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.io import load_yaml_strict
from spectramr.config.schemas.enums import AccelerationSchedule

__all__ = [
    "NATIVE_DEGRADATION_AXES",
    "SeverityAxesFile",
    "SeverityAxis",
    "load_file",
    "reject_degradation_range_bounds",
    "reject_severity_overlap",
    "require_chain_ranges",
]

#: Axes the digital twin's OWN forward pass applies, each modulated by its effective corruption
#: factor: severity multipliers on the built-in pipeline, not standalone registry operators.
NATIVE_DEGRADATION_AXES: frozenset[str] = frozenset(
    {
        "motion",
        "noise",
        "b0",
        "b1",
        "undersampling",
        "gibbs",
        "chemical_shift",
        "eddy_current",
        "spike_noise",
        "rf_zipper",
        "rf_crosstalk",
        "b0_distortion",
        "gradient_nonlinearity",
        "magic_angle",
    }
)


class SeverityAxis(BaseModel):
    """One degradation's physical severity range and schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    start: float
    end: float
    n_steps: int | None = Field(default=None, ge=2)
    # log is accepted here on purpose: it is defined on physical endpoints.
    schedule: AccelerationSchedule = AccelerationSchedule.LINEAR
    power: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def _distinct_endpoints(self) -> SeverityAxis:
        if self.start == self.end:
            raise ValueError(f"start and end must differ, both are {self.start}")
        return self


def reject_severity_overlap(
    severity_axes: Mapping[str, object], **other_owners: Mapping[str, object]
) -> None:
    """Raise when an axis in ``severity_axes`` is also keyed in another severity owner."""
    for field, owner in other_owners.items():
        both = sorted(set(severity_axes) & set(owner))
        if both:
            raise ValueError(
                f"{both} appear in both severity_axes and {field}: one owner per axis. "
                f"severity_axes carries the range and schedule, so drop them from {field}."
            )


def require_chain_ranges(field: str, ranges: Mapping[str, SeverityAxis], axes: Sequence[str]) -> None:
    """Raise for a range of an axis outside ``axes``, and for ``n_steps``, which a chain never reads."""
    if unknown := sorted(set(ranges) - set(axes)):
        raise ValueError(f"{field} names {unknown}, which are not in axes: {list(axes)}")
    if stepped := sorted(k for k, r in ranges.items() if r.n_steps is not None):
        raise ValueError(f"{field} {stepped}: n_steps is a sweep's grid size; a chain has no grid")


def reject_degradation_range_bounds(degradation_ranges: Mapping[str, object]) -> None:
    """Raise unless every ``degradation_ranges`` entry is a pair with 0 <= vmin <= vmax <= 1."""
    for feat, rng in degradation_ranges.items():
        if not isinstance(rng, Sequence) or len(rng) != 2:
            raise ValueError(
                f"degradation_ranges[{feat!r}] must be a (vmin, vmax) pair; got {rng!r}"
            )
        vmin, vmax = float(rng[0]), float(rng[1])
        if not (0.0 <= vmin <= vmax <= 1.0):
            raise ValueError(
                f"degradation_ranges[{feat!r}] = ({vmin}, {vmax}) must satisfy "
                "0 <= vmin <= vmax <= 1 (it remaps the corruption factor)."
            )


class SeverityAxesFile(BaseModel):
    """A file of per-degradation severity axes, keyed by registered degradation name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    axes: dict[str, SeverityAxis]


def load_file(path: str | Path) -> dict[str, SeverityAxis]:
    """Parse a severity-axes YAML into ``{name: SeverityAxis}``; shape only, no registry check.

    A missing file raises ``FileNotFoundError``; malformed YAML or a schema error raises
    ``ValueError``.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such file {str(p)!r}")
    try:
        raw = load_yaml_strict(p.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: {exc}") from exc
    return dict(SeverityAxesFile.model_validate(raw).axes)
