"""Whether every scan that the ranges of a config can draw can be made: asked once, before any scan."""

from __future__ import annotations

import itertools
import math
from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair, slice_of
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.data.plane.datasets._scanner_twin_dephasing import unmeasured_dephasing
from spectramr.data.plane.datasets._scanner_twin_disease import require_patient_options
from spectramr.data.plane.datasets._scanner_twin_drawn_patient import (
    require_patients,
)
from spectramr.data.plane.datasets._scanner_twin_draws import echo_drawn, view_of
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits
from spectramr.data.plane.datasets._scanner_twin_lines import sampled_lines
from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane.datasets._scanner_twin_ranges import whole as _whole
from spectramr.data.plane.datasets._scanner_twin_reception import acquired_support

__all__ = ["require_drawable", "unplayable"]


#: Drawn timing is asked for at this thickness or the scan's, whichever needs the longer echo.
_THIN_MM = 3.0


def unplayable(scanner: Any, anatomy: str, protocol: str, slice_mm: float, n: Any) -> str | None:
    """Why the library cannot write ``protocol`` of ``scanner`` at ``n``; None when it can. The one
    test of playability, of drawn timing and of the scan agent's."""
    try:
        if scanner.config.protocols[protocol].closed_form:
            scanner.sequence(anatomy, protocol, slice_mm, [pair(n)[0] // 2], n)
        else:
            scanner.encoded(anatomy, protocol, slice_mm, n)
    except ValueError as exc:
        return str(exc)
    return None


def _require_timing(scanner: Any) -> None:
    """Every corner of the drawn timing of every protocol must be written; the writer's limits are
    monotone in each time, so the inside of the box then is too."""
    config = scanner.config
    for name, row in config.protocols.items():
        if row.draw is None:
            continue
        spans = {k: v for k, v in row.draw if v is not None and k != "averages"}
        anatomies = [a for a, names in config.protocol_of.items() if name in names]
        for anatomy, corner in itertools.product(anatomies, itertools.product(*spans.values())):
            values = dict(zip(spans, corner, strict=True))
            low = values.get("te_ms") == spans.get("te_ms", (None,))[0]
            values = echo_drawn(row, values, lambda s, u=0.0 if low else 1.0: _whole(s, u))
            at = view_of(scanner, {}, {name: row.model_copy(update=values)})
            # The target is played at the matrix of the scan, whatever that of the protocol is.
            sizes = dict.fromkeys((row.matrix or config.matrix, config.matrix))
            thick = min(slice_of(config, anatomy), _THIN_MM)
            whys = (unplayable(at, anatomy, name, thick, n) for n in sizes)
            if (why := next(filter(None, whys), None)) is not None:
                raise ValueError(
                    f"scanner_twin.protocols.{name}.draw cannot be played at {values}: {why}"
                )
            within_limits(at, anatomy, name, thick)


def _require_written(scanner: Any) -> None:
    """Every protocol that states its timing must be written, so that a run stops when it loads and not
    at its first item. What it writes is not kept: an item may have another slice thickness."""
    config = scanner.config
    if ITEM_KINDS[config.item].own_sequence:
        return
    at = view_of(scanner, {}, dict(config.protocols))
    for name, row in config.protocols.items():
        if row.draw is not None or row.file is not None:
            continue
        for anatomy in (a for a, names in config.protocol_of.items() if name in names):
            for n in dict.fromkeys((scanner.acquired(name), config.matrix)):
                if why := unplayable(at, anatomy, name, slice_of(config, anatomy), n):
                    where = f"scanner_twin.protocols.{name}"
                    why = why.removeprefix(f"{where}: ")
                    raise ValueError(f"{where} of a {anatomy} at matrix {n}: {why}")


def _require_lines(config: Any) -> None:
    """Every corner of the drawn sampling must leave lines to draw beside the calibration lines."""
    for name, preset in config.scanners.items():
        draw = preset.draw
        if draw is None or not (draw.acceleration or draw.center_fraction or draw.line_pattern):
            continue
        for p_name, protocol in config.protocols.items():
            rows = protocol.matrix or pair(config.matrix)[0]
            support = acquired_support(rows, protocol.acquired_lines)
            corners = itertools.product(
                draw.line_pattern or [preset.line_pattern],
                draw.acceleration or (preset.acceleration,),
                draw.center_fraction or (preset.center_fraction,),
            )
            for pattern, acceleration, fraction in corners:
                whole = math.floor if acceleration == max(draw.acceleration or (0,)) else math.ceil
                if pattern == "equispaced":
                    acceleration = float(whole(acceleration))
                update = {
                    "line_pattern": pattern, "acceleration": acceleration,
                    "center_fraction": fraction,
                }  # fmt: skip
                try:
                    sampled_lines(preset.model_copy(update=update), support, 0)
                except ValueError as exc:
                    raise ValueError(
                        f"scanner_twin.scanners.{name}.draw: {update} cannot sample protocol "
                        f"{p_name!r}: {exc}"
                    ) from exc


def require_drawable(scanner: Any) -> None:
    """Refuse, before any scan, a range that holds a value no scan can be made of."""
    _require_lines(scanner.config)
    _require_timing(scanner)
    require_patients_of(scanner.config)
    require_patient_options(scanner)
    require_patients(scanner)
    _require_written(scanner)
    if why := unmeasured_dephasing(scanner.config):
        raise ValueError("scanner_twin." + "; ".join(why))
