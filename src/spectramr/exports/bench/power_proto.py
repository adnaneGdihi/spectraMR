"""Power backends (SPEC-LIFECYCLE-001 Q8); ``fake`` runs; ``tegrastats`` is an unvalidated stub."""

from spectramr.exports.bench.power import PowerStats, register_power_backend


@register_power_backend("tegrastats")
class TegrastatsBackend:
    """Jetson rail power from a ``tegrastats`` subprocess.

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side subprocess sampling; prototype, not measured.
    """

    measured = True
    unavailable_reason = None

    def start(self) -> None:
        raise NotImplementedError("SPEC-LIFECYCLE-001 Q8")

    def stop(self) -> PowerStats:
        raise NotImplementedError("SPEC-LIFECYCLE-001 Q8")


@register_power_backend("fake")
class FakeBackend:
    """Constant power so the whole harness runs on CPU in tests; its numbers are not a measurement.

    SPEC-LIFECYCLE-001 Q8. Cost class: none.
    """

    measured = False
    unavailable_reason = "fake backend: a test double, not a measurement"
    WATTS = 1.0

    def start(self) -> None:
        return None

    def stop(self) -> PowerStats:
        return PowerStats(mean_w=self.WATTS, peak_w=self.WATTS)
