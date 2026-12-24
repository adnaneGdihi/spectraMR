"""PAPI rapl-component energy (SPEC-LIFECYCLE-001 Q8); unvalidated here, no PAPI binding installed."""

from collections.abc import Callable

from spectramr.exports.bench.power import register_power_backend
from spectramr.exports.bench.power_sampler import CounterBackend, SensorUnavailableError

try:
    from pypapi import consts as papi_consts
    from pypapi import papi_low as papi

    HAVE_PYPAPI = True
except ImportError:
    papi = papi_consts = None
    HAVE_PYPAPI = False

PACKAGE_ENERGY_EVENT = "rapl:::PACKAGE_ENERGY:PACKAGE0"
_NJ_PER_J = 1e9


@register_power_backend("papi")
class PapiBackend(CounterBackend):
    """Package 0 energy in nJ through PAPI's rapl component (needs libpapi with that component).

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side PAPI read every 50 ms for the window.
    """

    def _open(self) -> Callable[[], float]:
        if not HAVE_PYPAPI:
            raise SensorUnavailableError("the pypapi package is not installed")
        try:
            papi.library_init(papi_consts.PAPI_VER_CURRENT)
            eventset = papi.create_eventset()
            papi.add_named_event(eventset, PACKAGE_ENERGY_EVENT)
            papi.start(eventset)
        except Exception as exc:  # pypapi raises its own PapiError family
            raise SensorUnavailableError(
                f"PAPI event {PACKAGE_ENERGY_EVENT} unavailable: {exc}"
            ) from exc

        def read_joules() -> float:
            return papi.read(eventset)[0] / _NJ_PER_J

        return read_joules
