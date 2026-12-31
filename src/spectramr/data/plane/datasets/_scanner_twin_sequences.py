"""The spin-echo sequences of one item, written and parsed side by side.

Each scan samples its own lines, so its ``.seq`` is new, and so is that of its target when the item
draws the timing: writing and parsing one takes longer than simulating it, and the library releases
the GIL for both.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_trajectories import readouts
from spectramr.data.plane.datasets._scanner_twin_gridding import require_covered
from spectramr.data.plane.datasets._scanner_twin_heart import engine_plays
from spectramr.data.plane.datasets._scanner_twin_images import image_of, pathway_of
from spectramr.data.plane.datasets._scanner_twin_library import (
    encoded_text,
    sequences,
    twin_library,
)
from spectramr.data.plane.datasets._scanner_twin_pulses import pulse_options, require_played

__all__ = ["prepare_sequences", "sequence_options", "write_spin_echo", "written"]

#: Enough dummy repetitions that every line has one signal at any B1, so the readout sum is shared.
DUMMIES = 8


def sequence_options(row: Any, matrix: Any, whole: bool = False) -> dict[str, Any]:
    """What the library's writer of ``row.family`` takes beside matrix, field of view and dwell time."""
    given = row.options(whole=whole) | pulse_options(row)
    if row.family == "spin_echo":
        return {**given, "dummies": DUMMIES}
    if row.family == "radial":  # stated, so that writer and undersampling count the same spokes
        return {**given, "spokes": readouts(row, matrix)}
    return given


def written(
    config: Any, anatomy: str, protocol: str, slice_mm: float, matrix: Any, device: Any,
    whole: bool = False,
) -> tuple[str, Any]:  # fmt: skip
    """``(.seq text, its encoding)`` of ``protocol``, or of its file, for the sequence engine. ``whole``: with
    the samples that ``sequence`` leaves out."""
    row, fov, library = config.protocols[protocol], fov_of(config, anatomy), sequences()[0]
    try:
        if row.file is not None:
            text = Path(row.file).read_text()
        else:
            text = library.write_sequence(
                row.family, matrix=pair(matrix), fov_mm=fov, slice_mm=slice_mm,
                dwell_us=row.dwell_us, **sequence_options(row, matrix, whole),
            )  # fmt: skip
        code = image_of(row, encoded_text(text, row.ideal_spoiling, pathway_of(row)))
        require_played(row, code.sequence)
        require_covered(code, matrix, fov, device)
    except (TypeError, ValueError) as exc:  # a writer names a missing option in a TypeError
        raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
    return text, code


def write_spin_echo(
    config: Any, anatomy: str, protocol: str, slice_mm: float, lines: Sequence[int], n: int
) -> tuple[str, Any]:
    """``(.seq text, parsed sequence)`` of the spin echo ``protocol`` sampling ``lines`` of ``n``."""
    pulseq = twin_library()[0]
    p, fov = config.protocols[protocol], fov_of(config, anatomy)
    text = pulseq.write_spin_echo(
        pulseq.SpinEchoProtocol(
            tr_ms=p.tr_ms, te_ms=p.te_ms, matrix=pair(n), fov_mm=fov, slice_mm=slice_mm,
            dwell_us=p.dwell_us, lines=lines, dummies=DUMMIES, b_value=p.b_value,
            b_axis="x" if p.b_axis == "trace" else p.b_axis,
            **{k: v for k in ("max_grad_mt_m", "max_slew_t_m_s", "pulse_ms") if (v := getattr(p, k)) is not None},
        )
    )  # fmt: skip
    return text, pulseq.read_pulseq(text.encode())


@lru_cache(maxsize=1)
def _pool(pid: int) -> ThreadPoolExecutor:
    """One per process: a forked loader worker does not get its parent's threads."""
    return ThreadPoolExecutor(min(8, len(os.sched_getaffinity(0))), "scanner-twin-seq")


def prepare_sequences(
    scanner: Any,
    anatomy: str,
    plays: list[tuple[str, int, list[int]]],
    slice_mm: float,
    preset: str,
) -> None:
    """Start the sequences ``acquire`` will ask ``scanner.sequence`` for: one per closed-form scan, and
    that of its target if the scanner holds none."""
    config = scanner.config
    if engine_plays(config, preset, anatomy):
        return
    pool = _pool(os.getpid())
    n = scanner.config.matrix
    for name, _, lines in plays:
        if not scanner.config.protocols[name].closed_form:
            continue
        keys = [(anatomy, name, slice_mm, tuple(lines), scanner.acquired(name))]
        if (anatomy, name) not in scanner._full:
            keys.append((anatomy, name, slice_mm, tuple(range(pair(n)[0])), n))
        for key in keys:
            scanner.ahead[key] = pool.submit(write_spin_echo, scanner.config, *key)
