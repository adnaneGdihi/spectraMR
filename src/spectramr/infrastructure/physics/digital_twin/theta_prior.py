"""Drawing from the twin's theta prior and holding a twin at a draw (SPEC-LIFECYCLE-001 D1).

``require_valid_prior`` is the one owner of what a declared prior may say against the twin it
multiplies; the hash, the witness and the training loop all call it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from spectramr.config.schemas.enums import TwinSeverityAxis
from spectramr.config.schemas.theta_prior import (
    ACCELERATION,
    PRIOR_KEY,
    AxisPrior,
    ThetaDraw,
    ThetaPriorConfig,
    prior_config_defects,
)
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.severity_scaling import (
    scalable_axes,
    scaled,
    severity_bound_violation,
)

__all__ = ["ThetaPriorSampler", "at_theta", "require_valid_prior", "theta_prior_defects"]


def _fixed(prior: AxisPrior, u: float, epoch: int) -> float:
    return float(prior.low)  # type: ignore[arg-type]


def _choice(prior: AxisPrior, u: float, epoch: int) -> float:
    cumulative = 0.0
    values = prior.values or ()
    for value, p in zip(values, prior.probabilities(), strict=True):
        cumulative += p
        if u < cumulative:
            return float(value)
    return float(values[-1])


def _log_uniform(prior: AxisPrior, u: float, epoch: int) -> float:
    low, high = float(prior.low), prior.high_at(epoch)  # type: ignore[arg-type]
    return math.exp(math.log(low) + (math.log(high) - math.log(low)) * u)


def _uniform(prior: AxisPrior, u: float, epoch: int) -> float:
    low, high = float(prior.low), prior.high_at(epoch)  # type: ignore[arg-type]
    return low + (high - low) * u


#: Inverse CDF per ``AxisPrior.family``.
_QUANTILE: dict[str, Callable[[AxisPrior, float, int], float]] = {
    "fixed": _fixed,
    "choice": _choice,
    "log_uniform": _log_uniform,
    "uniform": _uniform,
}


def _sample(prior: AxisPrior, u: float, epoch: int) -> float:
    """The multiplier of one axis at quantile ``u`` in ``[0, 1)``."""
    return _QUANTILE[prior.family](prior, u, epoch)


class ThetaPriorSampler:
    """Stateless draws from a ``ThetaPriorConfig``: theta is a function of the generator and epoch."""

    def __init__(self, prior: ThetaPriorConfig) -> None:
        self.prior = prior

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Column order of :meth:`as_row`: the declared axes, sorted by name."""
        return tuple(sorted(str(axis) for axis in self.prior.axes))

    def draw(self, generator: torch.Generator, *, epoch: int) -> ThetaDraw:
        """One draw, ramped by ``epoch``; consumes only ``generator`` (one CPU ``rand`` call).

        Cost class: host-side, once per training step; the values are host floats from a CPU
        generator, so nothing syncs a device.
        """
        names = self.axis_names
        quantiles = torch.rand(len(names), generator=generator, dtype=torch.float64).tolist()
        by_name = {str(axis): prior for axis, prior in self.prior.axes.items()}
        values = {
            name: _sample(by_name[name], u, epoch) for name, u in zip(names, quantiles, strict=True)
        }
        acceleration = values.pop(ACCELERATION, None)
        levels = {TwinSeverityAxis(name): value for name, value in values.items()}
        return ThetaDraw(levels=levels, acceleration=acceleration, epoch=epoch)

    def as_row(self, draw: ThetaDraw) -> torch.Tensor:
        """``(n_axes,)`` float32 CPU row in ``axis_names`` order."""
        named = {str(axis): value for axis, value in draw.levels.items()}
        if draw.acceleration is not None:
            named[ACCELERATION] = draw.acceleration
        return torch.tensor([named[name] for name in self.axis_names], dtype=torch.float32)

    def analytic_mass(self, epoch: int) -> dict[str, dict[str, float]]:
        """Exact ``axis -> regime -> mass`` of the prior at ``epoch`` (ramp applied)."""
        return {
            str(axis): {name: prior.mass(lo, hi, epoch) for name, (lo, hi) in prior.regimes.items()}
            for axis, prior in self.prior.axes.items()
            if prior.regimes
        }


@contextmanager
def at_theta(sim: Any, draw: ThetaDraw) -> Iterator[None]:
    """Hold ``sim`` (twin or ``TwinProvider``) at ``draw`` and restore every knob on exit.

    Built on ``severity_scaling.scaled`` and ``at_acceleration``, so a draw obeys the same laws
    and bounds as a held-out level. Host-side attribute writes, once per training step.
    """
    if isinstance(sim, TwinProvider):
        with sim._hold(lambda twin: at_theta(twin, draw)):
            yield
        return
    with ExitStack() as stack:
        if draw.levels:
            stack.enter_context(scaled(sim, draw.levels))
        if draw.acceleration is not None:
            stack.enter_context(sim.at_acceleration(draw.acceleration))
        yield


def theta_prior_defects(dt: Any) -> list[str]:
    """Every reason the prior declared on the twin config ``dt`` cannot be applied; empty if none."""
    prior: ThetaPriorConfig | None = getattr(dt, "theta_prior", None)
    if prior is None:
        return []
    defects = prior_config_defects(dt)
    live = scalable_axes(DigitalTwinSimulator, dt)
    for key, axis_prior in sorted(prior.axes.items(), key=lambda kv: str(kv[0])):
        name = str(key)
        if name == ACCELERATION:
            continue
        if TwinSeverityAxis(name) not in live:
            defects.append(f"{PRIOR_KEY}.axes[{name}]: the configured twin does not read {name}")
            continue
        low, high = axis_prior.support
        for level in (high, low):
            why = severity_bound_violation(DigitalTwinSimulator, dt, [name], level)
            if why is not None:
                defects.append(f"{PRIOR_KEY}.axes[{name}]: {why}")
                break
    return defects


def require_valid_prior(dt: Any) -> None:
    """Raise ``ValueError`` naming every defect of the prior declared on ``dt``."""
    defects = theta_prior_defects(dt)
    if defects:
        raise ValueError("; ".join(defects))
