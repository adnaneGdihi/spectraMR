"""Prototype of the F9 per-step latency meter (SPEC-LIFECYCLE-001 F9). Not registered, not imported.

The objective seam itself landed in ``optimization/tto/weight_objectives.py``; the meter stays a
prototype because it needs CUDA events in the step loop, which only a GPU run can measure.
"""

from collections.abc import Callable


class StepLatencyMeter:
    """Per-step ``cuda`` event pairs, read once per validation pass.

    ``event_factory`` is injectable so a CPU test can count ``elapsed_time`` calls.
    """

    def __init__(self, event_factory: Callable[[], object] | None = None) -> None:
        self._event_factory = event_factory

    def record_step(self) -> None:
        """Record one begin/end pair; no synchronisation. SPEC-LIFECYCLE-001 F9; prototype, not measured."""
        raise NotImplementedError("SPEC-LIFECYCLE-001 F9")

    def read_once(self) -> dict[str, float]:
        """``tta_step_latency_ms_mean`` and ``..._p95`` over the recorded pairs, then reset.

        One synchronisation per call. SPEC-LIFECYCLE-001 F9; prototype, not measured.
        """
        raise NotImplementedError("SPEC-LIFECYCLE-001 F9")
