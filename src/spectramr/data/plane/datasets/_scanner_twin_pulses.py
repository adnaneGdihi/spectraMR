"""``protocols.*.pulses``: the pulses that a written sequence gets, and how it is played with them. All
data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_pulses import DESIGNS
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["full_pulses", "pulse_options", "require_played", "transmitted"]

#: Flip angle up to which an SLR excitation is of the small-tip kind.
_SMALL_TIP = 30.0
#: Length of a pulse that the protocol leaves to the library, in ms.
_PULSE_MS = 2.0


def _designed(name: str, row: Any, protocol: Any) -> Any:
    """The library's ``RFPulse`` of ``row`` in the place ``name``."""
    knob, ms = f"protocols.*.pulses.{name}", protocol.pulse_ms or _PULSE_MS
    size = {"samples": round(ms * 1e3 / row.step_us), "duration_ms": ms}
    if row.design == "adiabatic":
        library = part(knob, "rf_design", ("adiabatic_pulse",))
        return library.adiabatic_pulse(
            name, **size, bandwidth_hz=row.bandwidth_hz, peak_hz=row.peak_hz, cutoff=row.cutoff
        )
    kind, flip = name, None
    if name == "excitation" and (protocol.flip_deg or 90.0) <= _SMALL_TIP:
        kind, flip = "small_tip", protocol.flip_deg
    library = part(knob, "rf_design", ("slr_pulse",))
    return library.slr_pulse(
        kind,
        **size,
        tbw=row.tbw,
        phase=row.phase,
        d1=row.ripple_in,
        d2=row.ripple_out,
        flip_deg=flip,
    )


def pulse_options(protocol: Any) -> dict[str, Any]:
    """What the writer of the sequence of ``protocol`` is given of its ``pulses``."""
    if (row := protocol.pulses) is None:
        return {}
    given = {name: _designed(name, design, protocol) for name, design in row.designs().items()}
    return given | ({"slice_offset_mm": row.slice_offset_mm} if row.slice_offset_mm else {})


def require_played(protocol: Any, seq: Any) -> None:
    """Refuse a designed pulse that ``seq`` does not play."""
    if protocol.pulses is None or not (designs := protocol.pulses.designs()):
        return
    library = part("protocols.*.pulses", "sequence_pathway", ("pulse_times",))
    used = {use for _, use in library.pulse_times(seq)}
    if unread := sorted(name for name in designs if DESIGNS[name] not in used):
        raise ValueError(f"pulses: family {protocol.family} plays no {' or '.join(unread)} pulse")


def full_pulses(row: Any) -> Any:
    """The library's ``FullPulses`` of the block ``row``, without its transmit array."""
    library = part("protocols.*.pulses", "full_pulses", ("FullPulses",))
    return library.FullPulses(
        tolerance=row.tolerance, relaxation_bound=row.relaxation_bound,
        slice_bins=row.slice_bins, slice_extent=row.slice_extent,
    )  # fmt: skip


@lru_cache(maxsize=8)
def _channels(
    file: str, field_t: float, cells: Any, m: Any, fov: Any, z: float, device: Any
) -> Any:
    knob = "protocols.*.pulses.transmit"
    grid = part(knob, "scanner_fields", ("positions",))
    where = grid.positions(cells, m, fov, offset_mm=z, device=device)
    library = part(knob, "solver_maps", ("solver_maps",))
    try:
        return library.solver_maps(file, where, field_t=field_t)[0]
    except (OSError, ValueError) as exc:
        raise ValueError(f"scanner_twin.{knob}: {file}: {exc}") from exc


def transmitted(full: Any, row: Any, maps: Any, m: Any, offset_mm: float) -> Any:
    """``full`` sent through the channels of the block ``row`` on the grid of ``maps``."""
    library = part("protocols.*.pulses.transmit", "full_pulses", ("TransmitArray",))
    fov = tuple(map(float, maps.fov_mm))
    grid = (tuple(maps.pd.shape), pair(m), fov, offset_mm, maps.pd.device)
    fields = _channels(row.file, float(maps.field_t), *grid)
    array = library.TransmitArray(fields, tuple(complex(*w) for w in row.weights))
    return replace(full, transmit=array)
