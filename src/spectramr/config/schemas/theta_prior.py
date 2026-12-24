"""Randomisation prior pi(theta) over the digital twin's severity levers (SPEC-LIFECYCLE-001 D1).

Mounted as ``physics.digital_twin.theta_prior``. A value is a multiplier on the twin's base
knob, held at cf=1; the physical bounds stay with the severity laws. Without a prior the twin
draws nothing extra and trains at its configured levels.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.enums import TwinSeverityAxis

__all__ = [
    "ACCELERATION",
    "PRIOR_KEY",
    "THETA_PRIOR_SCHEMA",
    "AxisPrior",
    "RampSpec",
    "ThetaDraw",
    "ThetaPriorConfig",
    "prior_config_defects",
    "theta_prior_sha256",
]

#: Schema tag inside the hashed record, so a change of the record layout changes every hash.
THETA_PRIOR_SCHEMA = "theta_prior/1"

_RANGED = ("uniform", "log_uniform")
#: Config path of the prior, for messages.
PRIOR_KEY = "physics.digital_twin.theta_prior"
#: The one prior key that is not a severity axis: the undersampling rate itself.
ACCELERATION = "acceleration"


class RampSpec(BaseModel):
    """S9: the upper bound grows from ``start_high`` to the axis' ``high`` over ``epochs``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    start_high: float = Field(gt=0)
    epochs: int = Field(ge=1)


class AxisPrior(BaseModel):
    """The distribution of one axis' multiplier; the physical bounds stay with the severity law."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    family: Literal["uniform", "log_uniform", "choice", "fixed"]
    low: float | None = Field(default=None, gt=0)
    high: float | None = Field(default=None, gt=0)
    values: tuple[float, ...] | None = None
    weights: tuple[float, ...] | None = None
    # G1 bins: regime name -> (lo, hi) multiplier interval whose sampled mass is floored.
    regimes: dict[str, tuple[float, float]] = Field(default_factory=dict)
    ramp: RampSpec | None = None

    @model_validator(mode="after")
    def _family_reads_its_own_fields(self) -> AxisPrior:
        """Each family names the fields it reads; any other set field would be unread."""
        allowed = {
            "uniform": {"low", "high", "ramp"},
            "log_uniform": {"low", "high", "ramp"},
            "choice": {"values", "weights"},
            "fixed": {"low"},
        }[self.family]
        unread = sorted(
            name
            for name in ("low", "high", "values", "weights", "ramp")
            if getattr(self, name) is not None and name not in allowed
        )
        if unread:
            raise ValueError(f"family {self.family!r} does not read {unread}")
        if self.family in _RANGED:
            if self.low is None or self.high is None or not self.low < self.high:
                raise ValueError(f"family {self.family!r} needs low < high")
            if self.ramp is not None and not self.low < self.ramp.start_high <= self.high:
                raise ValueError("ramp.start_high must lie in (low, high]")
        elif self.family == "fixed":
            if self.low is None:
                raise ValueError("family 'fixed' needs low (the held multiplier)")
        else:
            values, weights = self.values or (), self.weights
            if not values or any(not (math.isfinite(v) and v > 0) for v in values):
                raise ValueError("family 'choice' needs values, all finite and > 0")
            if weights is not None and (
                len(weights) != len(values)
                or any(not (math.isfinite(w) and w > 0) for w in weights)
            ):
                raise ValueError("choice weights must match values in length and be > 0")
        for name, (lo, hi) in self.regimes.items():
            if not 0 < lo < hi:
                raise ValueError(f"regime {name!r} needs 0 < lo < hi, got ({lo}, {hi})")
        return self

    def high_at(self, epoch: int) -> float:
        """Upper end of the support at ``epoch`` (the ramp applied); the top value otherwise."""
        if self.family == "choice":
            return max(self.values or ())
        if self.family == "fixed":
            return float(self.low)  # type: ignore[arg-type]
        if self.ramp is None:
            return float(self.high)  # type: ignore[arg-type]
        grown = min(max(epoch, 0) / self.ramp.epochs, 1.0)
        return self.ramp.start_high + (float(self.high) - self.ramp.start_high) * grown  # type: ignore[arg-type]

    @property
    def support(self) -> tuple[float, float]:
        """``(lowest, highest)`` multiplier the axis can take once any ramp has finished."""
        if self.family == "choice":
            return (min(self.values or ()), max(self.values or ()))
        if self.family == "fixed":
            return (float(self.low), float(self.low))  # type: ignore[arg-type]
        return (float(self.low), float(self.high))  # type: ignore[arg-type]

    def probabilities(self) -> tuple[float, ...]:
        """Normalised weights of a ``choice`` axis (uniform without ``weights``)."""
        values = self.values or ()
        weights = self.weights or (1.0,) * len(values)
        total = sum(weights)
        return tuple(w / total for w in weights)

    def mass(self, lo: float, hi: float, epoch: int) -> float:
        """Exact probability of ``[lo, hi)`` at ``epoch``; the top of the support is included."""
        top = self.support[1]
        if self.family in ("choice", "fixed"):
            atoms = (
                zip(self.values or (), self.probabilities(), strict=True)
                if self.family == "choice"
                else ((float(self.low), 1.0),)  # type: ignore[arg-type]
            )
            return sum(p for v, p in atoms if lo <= v < hi or (v == hi == top))
        a, b = float(self.low), self.high_at(epoch)  # type: ignore[arg-type]
        left, right = max(lo, a), min(hi, b)
        if right <= left:
            return 0.0
        if self.family == "log_uniform":
            return (math.log(right) - math.log(left)) / (math.log(b) - math.log(a))
        return (right - left) / (b - a)


class ThetaPriorConfig(BaseModel):
    """Per-axis priors; keys are ``TwinSeverityAxis`` values plus the single extra ``acceleration``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    axes: dict[TwinSeverityAxis | Literal["acceleration"], AxisPrior]
    min_regime_mass: float | None = Field(default=None, gt=0, lt=1)

    @model_validator(mode="after")
    def _names_at_least_one_axis(self) -> ThetaPriorConfig:
        if not self.axes:
            raise ValueError("theta_prior.axes is empty; delete the block to train without a prior")
        return self


@dataclass(frozen=True)
class ThetaDraw:
    """One realised draw: the levels applied at cf=1, the rate, and the epoch it was drawn in."""

    levels: Mapping[TwinSeverityAxis, float]
    acceleration: float | None
    epoch: int


def _owned_elsewhere(dt: Any, axis: str) -> str | None:
    """The explicitly declared twin key that already drives ``axis``, else None."""
    for key in ("degradation_ranges", "progressive_degradations", "severity_axes"):
        if key in dt.model_fields_set and axis in getattr(dt, key):
            return key
    return None


def prior_config_defects(dt: Any) -> list[str]:
    """What the twin config alone shows wrong with its prior; empty without a prior.

    The severity laws (an axis the twin does not read, a bound past its law) need the
    simulator, so ``digital_twin.theta_prior.theta_prior_defects`` adds them.
    """
    prior: ThetaPriorConfig | None = getattr(dt, "theta_prior", None)
    if prior is None:
        return []
    defects: list[str] = []
    if dt.apply_as_transform:
        defects.append(
            f"{PRIOR_KEY} is declared with apply_as_transform: true; the prior is drawn by the "
            "training loop for a strategy-held twin, so the transform route would not read it"
        )
    for key, axis_prior in sorted(prior.axes.items(), key=lambda kv: str(kv[0])):
        name = str(key)
        if name == ACCELERATION and (not dt.enable_undersampling or axis_prior.support[0] <= 1.0):
            defects.append(
                f"{PRIOR_KEY}.axes[acceleration] needs enable_undersampling: true and every "
                f"rate above 1 (lowest is {axis_prior.support[0]:g})"
            )
        owner = _owned_elsewhere(dt, name)
        if owner is not None:
            defects.append(
                f"{PRIOR_KEY}.axes[{name}] is also declared in physics.digital_twin.{owner}: "
                "one owner per axis"
            )
        if prior.min_regime_mass is None:
            continue
        epochs = (0,) if axis_prior.ramp is None else (0, axis_prior.ramp.epochs)
        for regime, (lo, hi) in axis_prior.regimes.items():
            starved = [e for e in epochs if axis_prior.mass(lo, hi, e) < prior.min_regime_mass]
            if starved:
                defects.append(
                    f"{PRIOR_KEY}.axes[{name}] regime {regime!r} has analytic mass "
                    f"{axis_prior.mass(lo, hi, starved[0]):.4f} at epoch {starved[0]}, below "
                    f"min_regime_mass {prior.min_regime_mass:g}"
                )
    return defects


def theta_prior_sha256(dt: Any) -> str | None:
    """SHA-256 of the canonical JSON of the prior and the twin base it multiplies.

    SPEC-LIFECYCLE-001 D1. Record: ``{"schema": "theta_prior/1", "prior": ..., "twin_base":
    dt.model_dump(mode="json", exclude={"theta_prior"})}`` with ``sort_keys=True``,
    ``separators=(",", ":")``, ``allow_nan=False``. Raises on a non-finite value and on every
    defect the config alone shows (never fail-open like ``config_fingerprint``); the severity
    laws are checked by ``require_valid_prior`` in infrastructure, which the manifest calls
    first. Returns None iff no prior is declared. Host-side, once per run.
    """
    prior = getattr(dt, "theta_prior", None)
    if prior is None:
        return None
    defects = prior_config_defects(dt)
    if defects:
        raise ValueError("; ".join(defects))
    record = {
        "schema": THETA_PRIOR_SCHEMA,
        "prior": prior.model_dump(mode="json"),
        "twin_base": dt.model_dump(mode="json", exclude={"theta_prior"}),
    }
    _require_finite(record, "theta_prior record")
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _require_finite(node: Any, path: str) -> None:
    """Raise on a non-finite float anywhere in ``node`` (a JSON dump writes it as null)."""
    if isinstance(node, float) and not math.isfinite(node):
        raise ValueError(f"{path} is not finite ({node}); a prior hash needs finite values")
    if isinstance(node, Mapping):
        for key, value in node.items():
            _require_finite(value, f"{path}.{key}")
    elif isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            _require_finite(value, f"{path}[{i}]")
