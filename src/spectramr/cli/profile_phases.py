"""Split one Scalene profile into separate training / validation reports.

Scalene writes **one outfile per process**, and its ``--profile-only`` narrows by
*filename substring* — so neither mechanism can separate the training phase from
the validation phase. The two interleave inside a single run and share their
callees: a UNet forward costs the same ``models/…py:N`` whether it runs under
``_execute_training_loop`` or under ``_run_validation``. Filtering by file can
only ever split the *frames*, never the *phases*.

What makes a real split possible is that scalene 2.3.0 records full call stacks by
default (top-level ``stacks``), each with a ``cpu_samples`` *fraction* of the run's
CPU (they sum to 1.0) -- never seconds, hence ``cpu_share`` throughout. Attributing
a sample by **which markers appear in its stack** captures callee time: a forward
under validation is validation time though its frame is in ``models/``. Hence
``stacks``, not the ``files`` section.

Three limits, stated rather than left to be discovered. **CPU only:** the payload
carries ``cpu_samples``/``c_time``/``python_time``/``count`` and nothing else, so
memory and GPU **cannot** be phase-split — hence the ``metric``/``excludes`` fields
on every report, without which a reader finds no memory column and concludes
validation allocates nothing. **Whole-run scope:** ``stacks`` is *not* filtered by
``--profile-only`` (verified against 2.3.0), so the split covers the whole run even
under ``--focus``. **Child processes are unseen:** Scalene profiles only the process
it launches, so with ``num_workers > 0`` batch preparation lands in NO bucket — a
data-bound run can look compute-bound. Both are carried in ``summary.json`` so the
artifact states its own scope.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

#: Hotspot rows kept per phase — capped so a 2,000-frame run does not write a
#: report nobody reads, and never silently: ``hotspots_truncated`` records the cut.
MAX_HOTSPOTS = 40


@dataclass(frozen=True)
class PhaseMarker:
    """One (file, function) pair whose presence in a stack names a phase.

    Matched as a **path suffix plus an exact function name**, never as a bare
    substring of the raw frame: ``'_run_validation' in frame`` would also match a
    future ``_run_validation_cascade`` and misfile its time.
    """

    phase: str
    file_suffix: str
    function: str
    #: ``--focus`` filter for the whole phase when its code spans a package (None: the one file).
    focus_prefix: str | None = None


#: Marker table, **most specific first** — :func:`classify_stack` returns the first
#: phase that matches, and that order is load-bearing. Every in-training validation
#: stack *also* contains ``_execute_training_loop``, because that is its caller, so
#: validation must be tested first or the whole phase is absorbed into training and
#: the split reports a plausible, entirely wrong answer. Pinned by
#: ``test_profile_phases.py::test_a_stack_with_both_markers_is_validation``.
#: ``_run_validation`` lives in ``pipelines/training/validation/run.py`` (not ``training_loop.py``) and
#: is what both the in-training gate and ``TrainingLoop.evaluate`` drive.
PHASE_MARKERS: tuple[PhaseMarker, ...] = (
    PhaseMarker(
        "validation",
        "pipelines/training/validation/run.py",
        "_run_validation",
        focus_prefix="pipelines/training/validation/",
    ),
    PhaseMarker(
        "train",
        "pipelines/training/loop/execute.py",
        "_execute_training_loop",
        focus_prefix="pipelines/training/loop/",
    ),
)

#: Where a sample lands when no marker appears in its stack. Setup, loader
#: startup, checkpoint writes and teardown belong to neither phase; a two-bucket
#: split would force them into one and overstate it. Reported, never dropped.
UNATTRIBUTED = "other"

PHASES: tuple[str, ...] = ("train", "validation", UNATTRIBUTED)


@dataclass(frozen=True)
class Frame:
    """One parsed stack frame: ``"<file> <func>:<lineno>;"``."""

    filename: str
    function: str
    lineno: int


def parse_frame(raw: str) -> Frame | None:
    """Parse one scalene stack frame, or ``None`` if it is not that shape.

    ``None`` rather than raising: one odd frame must not sink a whole profile, and
    a stack that parses nowhere classifies as :data:`UNATTRIBUTED` — visible.
    """
    text = raw.strip().rstrip(";")
    head, sep, lineno = text.rpartition(":")
    if not sep:
        return None
    filename, sep, function = head.rpartition(" ")
    if not sep:
        return None
    try:
        return Frame(filename=filename, function=function, lineno=int(lineno))
    except ValueError:
        return None


def classify_stack(frames: list[str]) -> str:
    """Name the phase a sampled stack belongs to.

    Marker order decides — see :data:`PHASE_MARKERS` for why validation first.
    """
    parsed = [f for f in (parse_frame(r) for r in frames) if f is not None]
    for marker in PHASE_MARKERS:
        for frame in parsed:
            if frame.function == marker.function and frame.filename.endswith(marker.file_suffix):
                return marker.phase
    return UNATTRIBUTED


def _leaf(frames: list[str]) -> Frame | None:
    """The innermost parseable frame — where the time was actually spent."""
    for raw in reversed(frames):
        parsed = parse_frame(raw)
        if parsed is not None:
            return parsed
    return None


@dataclass
class PhaseTotals:
    """Accumulated cost for one phase."""

    cpu_share: float = 0.0
    python_share: float = 0.0
    c_share: float = 0.0
    samples: int = 0
    #: ``(file, func, lineno)`` -> cpu share, keyed on the leaf frame.
    hotspots: dict[tuple[str, str, int], float] | None = None

    def __post_init__(self) -> None:
        if self.hotspots is None:
            self.hotspots = {}


def split_stacks(profile: dict[str, Any]) -> dict[str, PhaseTotals] | None:
    """Partition a loaded scalene profile's samples by phase.

    Returns ``None`` when the profile carries no ``stacks`` — a state to report,
    never one to infer: the caller records *why* the split is unavailable instead
    of writing an empty report that reads as "no validation time".
    """
    stacks = profile.get("stacks")
    if not stacks:
        return None

    totals = {phase: PhaseTotals() for phase in PHASES}
    for entry in stacks:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        frames, payload = entry
        if not isinstance(frames, list) or not isinstance(payload, dict):
            continue
        bucket = totals[classify_stack(frames)]
        cpu = float(payload.get("cpu_samples", 0.0) or 0.0)
        bucket.cpu_share += cpu
        bucket.python_share += float(payload.get("python_time", 0.0) or 0.0)
        bucket.c_share += float(payload.get("c_time", 0.0) or 0.0)
        bucket.samples += int(payload.get("count", 0) or 0)
        leaf = _leaf(frames)
        if leaf is not None and bucket.hotspots is not None:
            key = (leaf.filename, leaf.function, leaf.lineno)
            bucket.hotspots[key] = bucket.hotspots.get(key, 0.0) + cpu
    return totals


__all__ = [
    "MAX_HOTSPOTS",
    "PHASES",
    "PHASE_MARKERS",
    "UNATTRIBUTED",
    "Frame",
    "PhaseMarker",
    "PhaseTotals",
    "classify_stack",
    "parse_frame",
    "split_stacks",
]
