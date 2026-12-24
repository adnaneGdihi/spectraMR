"""The severity-law table: how a level ``s`` maps onto each simulator axis's attributes.

``SEVERITY_LAWS[(simulator class, axis)]`` holds the laws for one
:class:`~spectramr.config.schemas.enums.TwinSeverityAxis`;
:mod:`~spectramr.infrastructure.physics.severity_scaling` owns the mechanics that apply them.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.config.schemas.physics import MACQ_B1_METHODS
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.multi_acquisition import (
    MultiAcquisitionSimulator,
    resolved_b1_range,
    resolved_temporal_noise_std,
)

#: A scaled attribute: a float, or a ``(low, high)`` range.
Value = Any

#: Lowest power SNR (dB) a scaled noise range may reach (``DigitalTwinConfig.snr_min``).
SNR_FLOOR_DB = 1.0
#: Lowest retained k-space fraction a scaled Gibbs truncation may reach (schema ``ge``).
GIBBS_MIN_RETAINED = 0.3


@dataclass(frozen=True, slots=True)
class SeverityLaw:
    """How a level ``s`` scales one simulator attribute.

    Attributes:
        attr: The simulator attribute the law sets.
        scale: ``(value, s) -> scaled value``.
        refusal: ``(scaled value, simulator or None) -> reason`` it is out of bounds, else None.
        configured: ``config -> value`` the simulator is built with, or None when the
            simulator does not read the attribute (axis off, zero, or overridden).
        methods: The ``MultiAcquisitionSimulator`` methods that read ``attr``; None for all.
    """

    attr: str
    scale: Callable[[Value, float], Value]
    refusal: Callable[[Value, Any], str | None]
    configured: Callable[[Any], Value | None]
    methods: frozenset[str] | None = None

    def reads(self, method: str | None) -> bool:
        return self.methods is None or method in self.methods


def _times(value: float, s: float) -> float:
    return value * s


def _range_times(value: tuple[float, float], s: float) -> tuple[float, float]:
    return (value[0] * s, value[1] * s)


def _noise_std_times(snr_db: tuple[float, float], s: float) -> tuple[float, float]:
    # Power SNR: noise std x s is noise power x s^2.
    drop = 20.0 * math.log10(s)
    return (snr_db[0] - drop, snr_db[1] - drop)


def _gibbs_discarded_times(retained: float, s: float) -> float:
    return 1.0 - (1.0 - retained) * s


def _b1_deviation_times(value: tuple[float, float], s: float) -> tuple[float, float]:
    return (1.0 + (value[0] - 1.0) * s, 1.0 + (value[1] - 1.0) * s)


def _unbounded(_value: Value, _sim: Any) -> None:
    return None


def _at_most(limit: float) -> Callable[[Value, Any], str | None]:
    def refusal(value: float, _sim: Any) -> str | None:
        return None if value <= limit else f"{value:g} exceeds the bound {limit:g}"

    return refusal


def _snr_refusal(value: tuple[float, float], _sim: Any) -> str | None:
    low = value[0]
    return None if low >= SNR_FLOOR_DB else f"SNR floor {low:.2f} dB is below {SNR_FLOOR_DB:g} dB"


def _gibbs_refusal(value: float, _sim: Any) -> str | None:
    return None if value >= GIBBS_MIN_RETAINED else f"retained fraction {value:.3f} is below 0.3"


def _b1_refusal(value: tuple[float, float], _sim: Any) -> str | None:
    return None if value[0] > 0.0 else f"B1 range {value} reaches a non-positive flip scale"


def _noise_fraction_refusal(value: float, _sim: Any) -> str | None:
    snr_db = 20.0 * math.log10(1.0 / value)
    why = f"temporal SNR {snr_db:.2f} dB is below {SNR_FLOOR_DB:g} dB"
    return None if snr_db >= SNR_FLOOR_DB else why


def _macq_b1(cfg: Any) -> tuple[float, float] | None:
    return None if cfg.use_real_stack else resolved_b1_range(cfg.method, cfg.b1_range)


def _macq_noise(cfg: Any) -> float | None:
    if cfg.use_real_stack:
        return None
    return resolved_temporal_noise_std(cfg.method, cfg.temporal_noise_std)


def _macq_default(name: str) -> Any:
    return inspect.signature(MultiAcquisitionSimulator.__init__).parameters[name].default


def _bssfp_refusal(value: tuple[float, float], sim: Any) -> str | None:
    # One DFT period of beta = 2*pi*df*TR spans |df| < 1/(2*TR); beyond it B0 aliases.
    tr_ms = _macq_default("tr_bssfp_ms") if sim is None else sim.tr_bssfp_ms
    limit = 1.0 / (2.0 * tr_ms * 1e-3)
    peak = max(abs(value[0]), abs(value[1]))
    why = f"|df| {peak:g} Hz leaves the bSSFP period (+/-{limit:g} Hz at TR {tr_ms:g} ms)"
    return None if peak < limit else why


def _twin(*flags: str, value: str) -> Callable[[Any], Value | None]:
    """The twin config value when any of ``flags`` is on and the value is non-zero."""

    def configured(dt: Any) -> Value | None:
        v = getattr(dt, value)
        return v if any(getattr(dt, flag) for flag in flags) and v > 0 else None

    return configured


def _twin_chemical_shift(dt: Any) -> float | None:
    # A declared acquisition profile replaces chemical_shift_hz with its own shift.
    if dt.acquisition is not None:
        return None
    return _twin("enable_chemical_shift", value="chemical_shift_hz")(dt)


def _twin_gibbs(dt: Any) -> float | None:
    return dt.gibbs_truncation if dt.enable_gibbs and dt.gibbs_truncation < 1.0 else None


def _macq_range(name: str) -> Callable[[Any], Value | None]:
    """The class-default range, unless the arm feeds its measured stack (Path A)."""

    def configured(cfg: Any) -> Value | None:
        return None if cfg.use_real_stack else _macq_default(name)

    return configured


def _twin_law(attr: str, refusal: Callable[[Value, Any], str | None], *flags: str) -> SeverityLaw:
    return SeverityLaw(attr, _times, refusal, _twin(*flags, value=attr))


def _macq_law(
    attr: str,
    scale: Callable[[Value, float], Value],
    refusal: Callable[[Value, Any], str | None],
    *methods: str,
) -> SeverityLaw:
    return SeverityLaw(attr, scale, refusal, _macq_range(attr), frozenset(methods))


_DT = DigitalTwinSimulator
_MACQ = MultiAcquisitionSimulator
_MOTION = _twin("enable_motion", value="motion_severity")

SEVERITY_LAWS: dict[tuple[type, Axis], tuple[SeverityLaw, ...]] = {
    (_DT, Axis.MOTION): (SeverityLaw("_motion_severity", _times, _unbounded, _MOTION),),
    (_DT, Axis.B0): (_twin_law("b0_strength", _at_most(2.0), "enable_b0", "enable_b0_distortion"),),
    (_DT, Axis.B1): (_twin_law("b1_strength", _at_most(2.0), "enable_b1"),),
    (_DT, Axis.NOISE): (
        SeverityLaw("snr_range", _noise_std_times, _snr_refusal, lambda d: (d.snr_min, d.snr_max)),
    ),
    (_DT, Axis.GIBBS): (
        SeverityLaw("gibbs_truncation", _gibbs_discarded_times, _gibbs_refusal, _twin_gibbs),
    ),
    (_DT, Axis.EDDY_CURRENT): (_twin_law("eddy_strength", _at_most(1.0), "enable_eddy_current"),),
    (_DT, Axis.GRADIENT_NONLINEARITY): (
        _twin_law("gradient_nonlinearity_severity", _at_most(1e-3), "enable_gradient_nonlinearity"),
    ),
    (_DT, Axis.CHEMICAL_SHIFT): (
        SeverityLaw("chemical_shift_hz", _times, _at_most(6000.0), _twin_chemical_shift),
    ),
    # A probability, so 1 is the bound; the schema's own ceiling on the nominal value is 0.1.
    (_DT, Axis.SPIKE_NOISE): (_twin_law("spike_probability", _at_most(1.0), "enable_spike_noise"),),
    (_DT, Axis.RF_ZIPPER): (_twin_law("rf_zipper_intensity", _at_most(1.0), "enable_rf_zipper"),),
    (_DT, Axis.RF_CROSSTALK): (
        _twin_law("crosstalk_fraction", _at_most(0.3), "enable_rf_crosstalk"),
    ),
    (_MACQ, Axis.B0): (
        _macq_law("b0_range_hz", _range_times, _unbounded, "dual_echo"),
        _macq_law("b0_bssfp_range_hz", _range_times, _bssfp_refusal, "bssfp_banding"),
    ),
    (_MACQ, Axis.B1): (
        SeverityLaw(
            "b1_range", _b1_deviation_times, _b1_refusal, _macq_b1, frozenset(MACQ_B1_METHODS)
        ),
    ),
    (_MACQ, Axis.NOISE): (
        SeverityLaw(
            "temporal_noise_std",
            _times,
            _noise_fraction_refusal,
            _macq_noise,
            frozenset({"lowrank_temporal"}),
        ),
    ),
    (_MACQ, Axis.SUBVOXEL_SHIFT): (
        SeverityLaw(
            "subvoxel_max_shift_px",
            _times,
            _unbounded,
            lambda cfg: cfg.subvoxel_registration.max_shift_px,
            frozenset({"subvoxel_sr"}),
        ),
    ),
}

#: Axes a simulator method provably does not read, with the reason a level would be inert.
INERT_AXES: dict[tuple[type, str, Axis], str] = {
    (_MACQ, "mrf", Axis.B0): (
        "spoiled-GRE MRF at a fixed TE carries B0 only as a common phase, which the "
        "magnitude transient discards"
    ),
}
