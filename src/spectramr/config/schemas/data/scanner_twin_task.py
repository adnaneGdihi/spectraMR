"""``data.scanner_twin.corrects``: the errors that are the task, in the input and not in the target.
This module owns where each degradation of a config lands."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from spectramr.config.schemas.data.scanner_twin_draw import drawn_extremes
from spectramr.config.schemas.data.scanner_twin_families import thinned
from spectramr.config.schemas.data.scanner_twin_implants import shielded
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import magnetic_field
from spectramr.config.schemas.data.scanner_twin_saturation import held_by_target
from spectramr.core.scan_faults import FAULT_NAMES

__all__ = ["CENTRED_FAMILIES", "TASKS", "Task", "check_task", "degradations"]

TASKS: tuple[str, ...] = FAULT_NAMES
if TYPE_CHECKING:
    Task = str
else:
    Task = Literal[TASKS]
#: One line per excitation, so one excitation reads the k-space centre.
CENTRED_FAMILIES = ("spin_echo", "gradient_echo", "inversion_recovery")


def _errors(on: Callable[[Any], Any], scale: str | None = None) -> Callable[[Any, Any], bool]:
    """An error of size zero, or scaled by zero in every anatomy, is none."""

    def held(config: Any, scanner: Any) -> bool:
        errors = scanner.errors
        if errors is None or not on(errors):
            return False
        if scale is None or errors.draw is None:
            return True
        return max(getattr(row, scale)[1] for row in errors.draw.scales.values()) > 0

    return held


_moves = _errors(
    lambda e: e.motion and (e.motion.translation_mm > 0 or e.motion.rotation_deg > 0), "motion"
)


_drifts = _errors(lambda e: e.line_terms and e.line_terms.drifts)


def _nuisance(config: Any, *prefixes: str) -> bool:
    return config.functional is not None and config.functional.disturbed_by(prefixes)


#: Degradation to ``(config, scanner) -> whether the input has it``.
_ON: dict[str, Callable[[Any, Any], Any]] = {
    "motion": lambda c, s: (
        _moves(c, s)
        or (c.functional is not None and c.functional.moves())
        or (c.saturation is not None and c.saturation.motion is not None)
    ),
    "drift": lambda c, s: (
        _nuisance(c, "drift")
        or _drifts(c, s)
        or (s.session_drift is not None and s.session_drift.field)
        or (c.quantity is not None and getattr(c.quantity.scan, "drift_hz", 0.0) != 0)
    ),
    "physiology": lambda c, s: c.physiology is not None or _nuisance(c, "respiration", "cardiac"),
    "gradient_delay": _errors(lambda e: any(e.gradient_delay_us), "delay"),
    "eddy": _errors(
        lambda e: any(size for size, _ in e.eddy) or (e.line_terms and e.line_terms.eddy), "eddy"
    ),
    "gradient_nonlinearity": _errors(lambda e: e.gradient_nonlinearity is not None),
    "b0": lambda c, s: (
        s.b0_hz_max
        or any(s.b0_harmonics.values())
        or c.susceptibility
        or magnetic_field(c)
        or c.implants
        or s.magnet
        or (s.prescan and s.prescan.map_error_hz)
    ),
    "b1": lambda c, s: (
        s.b1_range != (1.0, 1.0)
        or s.b1_shading
        or s.coils.kind == "dielectric"
        or shielded(c)
        or any(p.pulses and p.pulses.transmit for p in c.protocols.values())
        or (s.coils.solver and s.coils.solver.transmit)
        or (s.prescan and s.prescan.flip_error)
    ),
    # Not listed for a series, which has no target without it.
    "receive_bias": lambda c, s: s.coils.kind != "seeded" and c.functional is None,
    "concomitant": lambda c, s: s.concomitant,
    "t2star": lambda c, s: c.susceptibility_dephasing or c.implants,
    "noise": lambda c, s: True,
    "undersampling": lambda c, s: s.acceleration > 1 or any(map(thinned, c.protocols.values())),
    "resolution": lambda c, s: any(p.matrix not in (None, c.matrix) for p in c.protocols.values()),
    "digitiser": lambda c, s: s.digitiser is not None,
    "artefacts": lambda c, s: s.artefacts or (s.receive and s.receive.interference),
    "echo": lambda c, s: s.receive and s.receive.echo,
    "receive_band": lambda c, s: s.receive and s.receive.band and s.receive.band.signal,
    "gradient_scale": lambda c, s: (
        (s.errors and any(s.errors.gradient_scale_error))
        or (s.session_drift is not None and s.session_drift.gain)
    ),
}


def _in_target(name: str, config: Any, scanner: Any) -> bool:
    """Whether the target has the degradation ``name`` of the input too."""
    if (config.saturation or config.quantity) is not None and config.corrects is not None:
        return held_by_target(config, name)
    if config.tracer is not None and config.tracer.target != "series":
        return False  # a map of the patient has none of the scanner's errors
    if ITEM_KINDS[config.item].drops_corrects:
        return name not in (config.corrects or ())
    if name in ("b0", "b1", "concomitant", "t2star"):
        return scanner.target_scanner != "ideal"
    if name == "receive_bias":
        return scanner.target_receive != "uniform"
    return name == "noise" and all(
        p.target_averages == p.averages and not (p.draw and p.draw.averages)
        for p in config.protocols.values()
    )


def degradations(config: Any, scanner: Any) -> dict[str, list[str]]:
    """The degradations of ``scanner``, in any of the values it draws: in the input alone, and in
    input and target alike."""
    presets = drawn_extremes(scanner)
    found: dict[str, list[str]] = {"input_only": [], "input_and_target": []}
    for name, on in _ON.items():
        if any(on(config, preset) for preset in presets):
            shared = _in_target(name, config, scanner)
            found["input_and_target" if shared else "input_only"].append(name)
    return found


def _check_pose(config: Any) -> None:
    centred = config.item != "volume" and all(
        p.family in CENTRED_FAMILIES and p.file is None for p in config.protocols.values()
    )
    want = "kspace_centre" if centred else "mean"
    for name, scanner in config.scanners.items():
        motion = scanner.errors and scanner.errors.motion
        if motion and "motion" in (config.corrects or ()) and motion.reference_pose != want:
            raise ValueError(
                f"scanner_twin.scanners.{name}.errors.motion.reference_pose must be {want} to "
                "correct motion here: the pose the target has"
            )
        if motion and motion.reference_pose == "kspace_centre" and not centred:
            raise ValueError(
                f"scanner_twin.scanners.{name}.errors.motion.reference_pose: kspace_centre needs "
                f"protocols of {CENTRED_FAMILIES} in a slice"
            )


def check_task(config: Any) -> None:
    """Raise when the input-only degradations of the config are not those ``corrects`` names."""
    _check_pose(config)
    if config.corrects is None:
        return
    if not config.corrects or len(set(config.corrects)) != len(config.corrects):
        raise ValueError(f"scanner_twin.corrects needs distinct names, got {config.corrects}")
    seen: set[str] = set()
    for name, scanner in config.scanners.items():
        found = degradations(config, scanner)
        if extra := [d for d in found["input_only"] if d not in config.corrects]:
            raise ValueError(
                f"scanner_twin.corrects {config.corrects}: scanners.{name} puts {extra} in the input "
                "and not in the target. Name it, take it out, or put it in both "
                "(docs/scanner_twin.rst, Correction tasks)"
            )
        seen |= set(found["input_only"])
    if missing := [d for d in config.corrects if d not in seen]:
        raise ValueError(
            f"scanner_twin.corrects names {missing}, which no scanner puts in the input alone "
            "(docs/scanner_twin.rst, Correction tasks)"
        )
