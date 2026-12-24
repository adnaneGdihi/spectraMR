"""NVIDIA board energy from NVML (SPEC-LIFECYCLE-001 Q8); see ``power`` for the software needed."""

from collections.abc import Callable

from spectramr.exports.bench.power import register_power_backend
from spectramr.exports.bench.power_sampler import CounterBackend, SensorUnavailableError

try:
    import pynvml

    HAVE_PYNVML = True
except ImportError:
    pynvml = None
    HAVE_PYNVML = False

DEVICE_INDEX = 0
_MJ_PER_J = 1e3


@register_power_backend("nvml")
class NvmlBackend(CounterBackend):
    """GPU 0's ``nvmlDeviceGetTotalEnergyConsumption`` (mJ since driver load; Volta or newer).

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side NVML query every 50 ms for the window.
    """

    def _open(self) -> Callable[[], float]:
        if not HAVE_PYNVML:
            raise SensorUnavailableError("the pynvml package is not installed")
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(DEVICE_INDEX)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except pynvml.NVMLError as exc:
            raise SensorUnavailableError(
                f"NVML energy counter unavailable on GPU {DEVICE_INDEX}: {exc}"
            ) from exc

        def read_joules() -> float:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / _MJ_PER_J

        return read_joules
