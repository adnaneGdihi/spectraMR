"""``data.scanner_twin.sequence_limits``: every protocol is held to them once, before any scan. The lines that an
item leaves out only lower its RF, so the whole sequence stands for it. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["within_limits"]

_KNOB = "sequence_limits"


def _limits(row: Any) -> Any:
    library = part(_KNOB, "sequence_limits", ("SequenceLimits",))
    hardware = None
    if row.hardware is not None:
        safe = part(f"{_KNOB}.hardware", "sequence_safety", ("SafeAxis",))
        hardware = {axis: safe.SafeAxis(**v.model_dump()) for axis, v in row.hardware.items()}
    return library.SequenceLimits(**row.model_dump(exclude={"hardware"}), hardware=hardware)


def _text(scanner: Any, anatomy: str, protocol: str, slice_mm: float) -> str:
    """The sequence of ``protocol`` with all its lines, at the matrix that it acquires."""
    config, n = scanner.config, scanner.acquired(protocol)
    if config.volume is not None:
        return scanner.full_sequence(anatomy, protocol, slice_mm)[0]
    if config.protocols[protocol].closed_form:
        return scanner.sequence(anatomy, protocol, slice_mm, list(range(pair(n)[0])), n)[0]
    return scanner.encoded(anatomy, protocol, slice_mm, n)[0]


def within_limits(scanner: Any, anatomy: str, protocol: str, slice_mm: float) -> dict[str, Any]:
    """The library's estimates for ``protocol``; ``{}`` without limits. Raises for a sequence beyond them."""
    if (row := scanner.config.sequence_limits) is None:
        return {}
    text = _text(scanner, anatomy, protocol, slice_mm)
    library = part(_KNOB, "sequence_limits", ("refuse_beyond",))
    try:
        return library.refuse_beyond(text, _limits(row), device=scanner.device)
    except ValueError as exc:
        raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
