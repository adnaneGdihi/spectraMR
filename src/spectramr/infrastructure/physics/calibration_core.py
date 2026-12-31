"""The region of the measured input that k-space cold diffusion calibrates coil maps from.

``physics.coil_processing.estimation.calibration_region`` selects it:

* ``full_input_acs`` (default): the input's own centred ``acs_size`` box, exactly as runs
  before this knob calibrated. At high rungs that box can be wider than any mask keeps.
* ``guaranteed_core``: the input restricted to the k-space every mask of the ladder keeps
  (``KSpaceUndersamplingProcess.guaranteed_core_plane``), as deployment has it. An
  estimator box outside the core, a family without one, or a core that cannot be checked
  is never admitted. ``calibration_admission`` is the one decision: the audit witness
  runs it, and so does every batch here (the core read once per shape), raising its reason.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.calibration_box import core_extent, core_rows, rows_defect
from spectramr.infrastructure.physics.coil_sensitivity import (
    _read,
    estimate_smaps,
    estimate_smaps_from_measurement,
    resolve_estimation_settings,
)

__all__ = [
    "ADMITTED",
    "BOX_METHODS",
    "CALIBRATION_REGIONS",
    "CORE_STATUSES",
    "NOT_CHECKED",
    "REFUSED",
    "CalibrationAdmission",
    "CoreReading",
    "box_defect",
    "calibration_admission",
    "calibration_record",
    "calibration_region",
    "calibration_rows",
    "core_extent",
    "declared_calibration_region",
    "effective_estimation",
    "estimate_conditioning_smaps",
    "historical_region_notice",
    "read_core",
]

#: The declared default keeps every run calibrated before the knob existed byte-identical.
CALIBRATION_REGIONS = ("full_input_acs", "guaranteed_core")

#: Estimators that read a centred ``acs_size`` box of the measurement.
BOX_METHODS = ("power_iter", "espirit")

_DEFAULTS = inspect.signature(estimate_smaps).parameters


def effective_estimation(config: object) -> tuple[str, int, int]:
    """``(method, acs_size, kernel_size)`` the estimator runs with, defaults filled in."""
    method, kwargs = resolve_estimation_settings(config)
    acs = int(kwargs.get("acs_size", _DEFAULTS["acs_size"].default))  # type: ignore[call-overload]
    kernel = int(kwargs.get("kernel_size", _DEFAULTS["kernel_size"].default))  # type: ignore[call-overload]
    return method, acs, kernel


def calibration_rows(config: object) -> int | None:
    """The declared ``acs_rows``, or None for the square ``acs_size`` box."""
    rows = resolve_estimation_settings(config)[1].get("acs_rows")
    return None if rows is None else int(rows)  # type: ignore[call-overload]


def declared_calibration_region(config: object) -> object | None:
    """The ``calibration_region`` the config declares, as written; None when it declares none."""
    physics = _read(config, "physics")
    processing = _read(physics, "coil_processing") if physics is not None else None
    estimation = _read(processing, "estimation") if processing is not None else None
    return _read(estimation, "calibration_region") if estimation is not None else None


def _unknown_region(region: str) -> str:
    return (
        f"physics.coil_processing.estimation.calibration_region={region!r}; expected one "
        f"of {CALIBRATION_REGIONS}."
    )


def calibration_region(config: object) -> str:
    """The declared ``calibration_region``; raises on a value no region implements."""
    region = declared_calibration_region(config)
    region = CALIBRATION_REGIONS[0] if region is None else str(region)
    if region not in CALIBRATION_REGIONS:
        raise ConfigurationError(_unknown_region(region))
    return region


def box_defect(method: str, acs_size: int, h: int, w: int, side: int) -> str | None:
    """Why a centred ``acs_size`` box reaches outside a core of ``side`` at ``h`` x ``w``, or None."""
    if min(acs_size, h) > side or min(acs_size, w) > side:
        return (
            f"physics.coil_processing.estimation.acs_size={acs_size} ({method}) calibrates "
            f"from a centred {acs_size}x{acs_size} box, but the mask ladder guarantees only a "
            f"centred {side}x{side} box at {h}x{w} at every rung: the coil maps would read "
            f"k-space the model's input lacks at the top rungs. Set acs_size <= {side}."
        )
    return None


ADMITTED, NOT_CHECKED, REFUSED = "admitted", "not_checked", "refused"

#: What reading the ladder's guaranteed core can give; every status but these two refuses.
CORE_STATUSES = ("kept", "no_ladder", "unbuildable", "no_core", "no_axis")


@dataclass(frozen=True)
class CoreReading:
    """The ladder's guaranteed core as read for the audit.

    ``kept``: a core of ``height`` x ``width`` whose largest centred square has ``side``,
    and which keeps ``rows`` centred rows of those ``side`` columns.
    ``no_ladder``: the forward process is no mask cascade. ``unbuildable``, ``no_core``
    and ``no_axis``: the process does not build, its family declares no core, or no
    rung keeps the declared core whole; ``why`` says which.
    """

    status: str
    why: str = ""
    height: int = 0
    width: int = 0
    side: int = 0
    rows: int = 0


def read_core(process: Any, shape: tuple[int, int], device: Any) -> tuple[CoreReading, Any]:
    """``(reading, plane)`` of ``process``'s core at ``shape``, for the audit and the runtime.

    No core plane at all (no process, or no mask cascade) is ``no_ladder``; ``plane`` is the
    ``[1, 1, H, W]`` core when ``kept``, else None. One host read per call.
    """
    plane_of = getattr(process, "guaranteed_core_plane", None)
    if plane_of is None:
        return CoreReading("no_ladder"), None
    try:
        plane = plane_of(shape, device)
    except NotImplementedError as exc:
        family = getattr(process, "mask_type", None)
        why = f"{exc} Coil maps calibrate only from k-space every mask keeps, so "
        why += f"acceleration_type {family!r} cannot condition this model."
        return CoreReading("no_core", why), None
    except ValueError as exc:  # a declared core that no rung keeps whole, or no line axis
        return CoreReading("no_axis", str(exc)), None
    core = plane[0, 0].detach().cpu() > 0
    h, w, side = core_extent(core)
    rows = core_rows(core, side)
    return CoreReading("kept", height=h, width=w, side=side, rows=rows), plane


def historical_region_notice(region: object | None, method: str, acs_size: int) -> str:
    """The notice for maps calibrated from the input's full ACS box, not the guaranteed core."""
    return (
        f"calibration_region is {region or 'undeclared'}: the {method} maps read the input's "
        f"centred {acs_size} box, which the guaranteed core does not bound, so at high rungs "
        "they can carry k-space the model's input lacks. Compare such an arm only with arms "
        "calibrated the same way, or declare guaranteed_core."
    )


def _unchecked(why: str) -> str:
    return (
        "physics.coil_processing.estimation.calibration_region=guaranteed_core is declared "
        f"but not checked: {why}, so the coil maps cannot be confined to the core. Use "
        "full_input_acs, or a box estimator (power_iter, espirit) on a mask ladder."
    )


@dataclass(frozen=True)
class CalibrationAdmission:
    """``outcome``: admitted, not_checked or refused; ``reason`` explains a refusal or a declared core left unchecked."""

    outcome: str
    reason: str | None = None


def calibration_admission(
    takes_maps: bool,
    region: object | None,
    estimation: Callable[[], tuple[str, int]],
    read_core: Callable[[], CoreReading],
    rows: int | None = None,
) -> CalibrationAdmission:
    """Whether the audit admits the region an arm's conditioning coil maps calibrate from.

    The facts are read lazily, in the order the decision needs them: ``estimation`` gives
    ``(method, acs_size)`` and ``read_core`` the ladder's core. Only a declared
    ``guaranteed_core`` is checked; ``full_input_acs``, no declaration and a model without
    coil maps are not, and neither is a core the audit cannot read against the box.
    ``rows`` is the box's declared ``acs_rows``.
    """
    if not takes_maps:
        return CalibrationAdmission(NOT_CHECKED)
    if region is not None and str(region) not in CALIBRATION_REGIONS:
        return CalibrationAdmission(REFUSED, _unknown_region(str(region)))
    if region is None or str(region) != "guaranteed_core":
        return CalibrationAdmission(NOT_CHECKED)
    method, acs = estimation()
    if method not in BOX_METHODS:
        return CalibrationAdmission(
            NOT_CHECKED, _unchecked(f"the {method} estimator reads no centred box")
        )
    core = read_core()
    if core.status not in CORE_STATUSES:
        raise ValueError(f"unknown core status {core.status!r}; expected one of {CORE_STATUSES}")
    if core.status == "no_ladder":
        return CalibrationAdmission(
            NOT_CHECKED, _unchecked("the forward process has no mask ladder")
        )
    if core.status != "kept":
        return CalibrationAdmission(REFUSED, core.why)
    defect = box_defect(method, acs, core.height, core.width, core.side)
    defect = defect or rows_defect(rows, core.height, core.rows)
    return CalibrationAdmission(ADMITTED if defect is None else REFUSED, defect)


def _from_full_input_acs(
    measurement: torch.Tensor, *, process: Any, config: object, log_scaled: bool
) -> torch.Tensor | None:
    return estimate_smaps_from_measurement(measurement, config=config, log_scaled=log_scaled)


def _core_reading(process: Any, shape: tuple[int, int], device: Any) -> tuple[CoreReading, Any]:
    """``read_core``, cached per shape and device while the process hands out the same plane."""
    readings, slot = getattr(process, "calibration_readings", {}), (*shape, str(device))
    hit = readings.get(slot)
    if hit is not None and process.guaranteed_core_plane(shape, device) is hit[1]:
        return hit
    reading = read_core(process, shape, device)
    if reading[1] is not None:  # a kept core; the reading syncs with the host
        readings[slot] = reading
    return reading


def _admitted_core(process: Any, measurement: torch.Tensor, config: object) -> torch.Tensor:
    """The core plane at this shape if ``calibration_admission`` admits it, else its reason raised.

    Decided on every call, so train, validation and predict each get their own verdict."""
    shape = (int(measurement.shape[-2]), int(measurement.shape[-1]))
    reading = cache(lambda: _core_reading(process, shape, measurement.device))
    admission = calibration_admission(
        True,  # this run is estimating coil maps, so its model takes them
        declared_calibration_region(config),
        lambda: effective_estimation(config)[:2],
        lambda: reading()[0],
        calibration_rows(config),
    )
    if admission.outcome != ADMITTED:
        raise ConfigurationError(admission.reason or admission.outcome)
    return reading()[1]


def _from_guaranteed_core(
    measurement: torch.Tensor, *, process: Any, config: object, log_scaled: bool
) -> torch.Tensor | None:
    core = _admitted_core(process, measurement, config)
    restricted = measurement * core.to(measurement.real.dtype)
    return estimate_smaps_from_measurement(restricted, config=config, log_scaled=log_scaled)


_REGIONS = {"full_input_acs": _from_full_input_acs, "guaranteed_core": _from_guaranteed_core}


def estimate_conditioning_smaps(
    measurement: torch.Tensor, *, process: Any, config: object, log_scaled: bool
) -> torch.Tensor | None:
    """Coil maps from the declared ``calibration_region`` of ``measurement``.

    The one calibration of training, validation and predict, so a checkpoint is
    graded and deployed with the maps it trained with.

    Raises:
        ConfigurationError: an unknown region; under ``guaranteed_core``, any core
            ``calibration_admission`` does not admit, with the audit's reason.
    """
    estimate = _REGIONS[calibration_region(config)]
    return estimate(measurement, process=process, config=config, log_scaled=log_scaled)


def calibration_record(config: object) -> dict[str, Any]:
    """The provenance block of the calibration as configured: region, method, box and kernel."""
    method, acs, kernel = effective_estimation(config)
    record = {"region": calibration_region(config), "method": method}
    record |= {"acs_size": acs, "kernel_size": kernel}
    rows = calibration_rows(config)
    return record if rows is None else record | {"acs_rows": rows}
