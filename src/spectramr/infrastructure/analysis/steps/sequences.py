"""Estimates for a Pulseq sequence and the design of RF pulses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field, ValidationError, model_validator

from spectramr.data.analysis import Pulse
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import library

#: The library's own words, in every file these steps write.
NOT_A_CLEARANCE = (
    "Research estimates only. Not a safety check: nothing here clears a sequence for use on a "
    "person or an animal. Only the scanner's own monitor decides what may be played."
)
NOT_SAR = "B1+rms is relative RF heating, not SAR."


class IecOptions(AnalysisOptions):
    #: The coil's largest field change per gradient at the patient, T per (T/m).
    reach_m: float = Field(gt=0)
    mode: Literal["normal", "first_level"] = "normal"


class SafetyOptions(AnalysisOptions):
    #: The raster the gradients are read on; it should divide the file's.
    dt_s: float = Field(default=1e-5, gt=0)
    iec: IecOptions | None = None
    #: What the RF is averaged over; None is the duration of the sequence.
    rf_period_s: float | None = Field(default=None, gt=0)


class _SafeAxis(AnalysisOptions):
    tau_ms: tuple[float, float, float]
    weights: tuple[float, float, float]
    stim_limit_t_m_s: float
    g_scale: float


def _hardware(given: Mapping[str, Any]) -> dict[str, Any]:
    """The SAFE parameters of a coil from its JSON file: ``x``, ``y`` and ``z``."""
    if set(given) != {"x", "y", "z"}:
        raise ValueError(f"the SAFE file needs x, y and z alone, got {sorted(given)}")
    try:
        axes = {name: _SafeAxis.model_validate(axis) for name, axis in given.items()}
    except ValidationError as exc:
        raise ValueError(f"the SAFE file: {exc}") from None
    return {
        name: library("sequence_safety").SafeAxis(**axis.model_dump())
        for name, axis in axes.items()
    }


def _check_safety(o: SafetyOptions, given: Mapping[str, Any], counts: Any) -> None:
    if "safe_hardware" in given:
        _hardware(given["safe_hardware"])
    if "sequence" in given:
        _exposure(o, given["sequence"])  # refuses an rf_period_s below the length of the RF


def _exposure(o: SafetyOptions, sequence: Any) -> dict[str, Any]:
    return library("sequence_safety").sequence_rf_exposure(sequence.parsed, period_s=o.rf_period_s)


def _peaks(stimulation: Mapping[str, Any], dt_s: float) -> dict[str, Any]:
    """The largest percentage of the limit, of the axes together and of each, and when."""
    total, axes = stimulation["total"].max(0), stimulation["percent"].amax(0)
    return {
        "largest_percent_of_limit": total.values,
        "at_s": total.indices * dt_s,
        "largest_percent_per_axis": dict(zip("xyz", axes.tolist(), strict=True)),
    }


@register_analysis(
    "sequence_safety",
    options=SafetyOptions,
    reads={"sequence": "sequence", "safe_hardware?": "json"},
    writes={"report": "json"},
    uses=(
        "sequence_safety.SafeAxis",
        "sequence_safety.iec_pns",
        "sequence_safety.safe_pns",
        "sequence_safety.sequence_rf_exposure",
    ),
    check=_check_safety,
)
def sequence_safety(o: SafetyOptions, sequence: Any, safe_hardware: Any = None) -> dict[str, Any]:
    """Estimates of nerve stimulation (SAFE with a coil's parameters, IEC with ``iec``) and of RF
    exposure of a sequence as designed. A research estimate; it clears nothing for use on people."""
    report = {
        "notice": NOT_A_CLEARANCE,
        "duration_s": sequence.parsed.duration_s,
        "rf": {"notice": NOT_SAR, **_exposure(o, sequence)},
    }
    if o.iec or safe_hardware is not None:
        gradients = sequence.gradients(o.dt_s)
        if o.iec:
            found = library("sequence_safety").iec_pns(gradients, o.dt_s, **o.iec.kw())
            report["iec_60601_2_33"] = _peaks(found, o.dt_s)
        if safe_hardware is not None:
            found = library("sequence_safety").safe_pns(gradients, o.dt_s, _hardware(safe_hardware))
            report["safe"] = _peaks(found, o.dt_s)
    return {"report": report}


class MultibandOptions(AnalysisOptions):
    offsets_hz: tuple[float, ...] = Field(min_length=2)
    phases: Literal["schroeder", "zero"] = "schroeder"


class RfDesignOptions(AnalysisOptions):
    kind: Literal["small_tip", "excitation", "inversion", "refocusing"]
    samples: int = Field(ge=16, le=1024)
    duration_ms: float = Field(gt=0)
    tbw: float = Field(ge=1)
    phase: Literal["linear", "minimum", "maximum"] = "linear"
    d1: float = Field(default=0.01, gt=0, lt=0.2)
    d2: float = Field(default=0.01, gt=0, lt=0.2)
    #: For ``small_tip`` alone, which needs it.
    flip_deg: float | None = Field(default=None, gt=0, le=30)
    multiband: MultibandOptions | None = None

    @model_validator(mode="after")
    def _flip_is_of_a_small_tip(self) -> RfDesignOptions:
        if (self.kind == "small_tip") != (self.flip_deg is not None):
            raise ValueError("flip_deg belongs to kind small_tip, and small_tip needs it")
        return self


def _design(o: RfDesignOptions) -> Any:
    pulse = library("rf_design").slr_pulse(**o.kw("multiband"))
    if o.multiband is None:
        return pulse
    return library("rf_design").multiband(pulse, o.multiband.offsets_hz, o.multiband.phases)


def _check_design(o: RfDesignOptions, given: Any, counts: Any) -> None:
    """Only the design tells whether tbw, ripples, samples and bands go together; it is quick."""
    _design(o)


@register_analysis(
    "rf_design",
    options=RfDesignOptions,
    reads={},
    writes={"pulse": "pulse", "report": "json"},
    uses=("rf_design.multiband", "rf_design.slr_pulse", "sequence_safety.rf_exposure"),
    check=_check_design,
)
def rf_design(o: RfDesignOptions) -> dict[str, Any]:
    """A slice-selective pulse by the Shinnar-Le Roux transform, or several bands of it."""
    pulse = _design(o)
    samples = torch.from_numpy(np.asarray(pulse.rf_hz, dtype=np.complex128))
    exposure = library("sequence_safety").rf_exposure(
        samples, pulse.dt_s, period_s=pulse.duration_s
    )
    report = {
        "notice": NOT_A_CLEARANCE,
        "peak_hz": samples.abs().max(),
        **{
            n: getattr(pulse, n)
            for n in ("dt_s", "duration_s", "flip_deg", "passband_hz", "stopband_hz")
        },
        "rf": {"notice": NOT_SAR, **exposure},
    }
    return {"pulse": Pulse(pulse.rf_hz, pulse.dt_s), "report": report}
