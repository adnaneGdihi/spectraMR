"""Power-backend registry (SPEC-LIFECYCLE-001 Q8): real sensors only, never an estimate.

A backend reads a hardware energy counter around the measured window. When its sensor is absent
or unreadable it reports why in ``unavailable_reason`` and returns no stats, so the bench report
keeps ``power_*`` null with that reason. Software each backend needs (none is a hard dependency):

* ``rapl``: Linux powercap, ``/sys/class/powercap/intel-rapl:*/energy_uj`` (Intel and AMD CPUs).
  Since kernel 5.10 (CVE-2020-8694) ``energy_uj`` is readable by root only; grant read access
  with ``chmod -R a+r /sys/class/powercap/intel-rapl*`` (as root, per boot) or run as root.
  A PermissionError is reported as the reason. The counter wraps at ``max_energy_range_uj``.
* ``nvml``: NVIDIA board energy via the ``pynvml`` (``nvidia-ml-py``) package and a driver
  exposing NVML (the library behind ``nvidia-smi``); Volta or newer for the energy counter.
* ``papi``: PAPI's ``rapl`` component through the ``pypapi`` binding; needs libpapi built with
  the rapl component and the same powercap access as ``rapl``.
* ``tegrastats``: Jetson rails; not implemented, no Jetson hardware is available.

Intel oneAPI (``sycl-ls``, ``vtune``) and VTune's power-analysis collector are external
profilers, not read here; use them to cross-check a counter reading, not as a backend.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeVar

from spectramr.domain.exceptions import ConfigurationError

POWER_BACKENDS: dict[str, type] = {}

_T = TypeVar("_T", bound=type)


@dataclass(frozen=True)
class PowerStats:
    """Power over one measured window, in watts."""

    mean_w: float
    peak_w: float


class PowerBackend(Protocol):
    """Sample board power around a measured window; ``measured`` is False for a test double.

    ``stop`` returns ``None`` when the sensor could not be read; ``unavailable_reason`` then
    (and for a test double) states why.
    """

    measured: bool
    unavailable_reason: str | None

    def start(self) -> None: ...

    def stop(self) -> PowerStats | None: ...


def register_power_backend(name: str) -> Callable[[_T], _T]:
    """Record the decorated class under ``name`` in :data:`POWER_BACKENDS`."""

    def decorate(cls: _T) -> _T:
        POWER_BACKENDS[name] = cls
        return cls

    return decorate


def get_power_backend(name: str) -> PowerBackend:
    """Instantiate the backend registered as ``name``.

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side, once per run.

    Raises:
        ConfigurationError: ``name`` is not registered (never a default backend).
    """
    from spectramr.exports.bench import (  # noqa: F401  (registers the backends)
        power_nvml,
        power_papi,
        power_proto,
        power_rapl,
    )

    if name not in POWER_BACKENDS:
        raise ConfigurationError(
            f"unknown power backend {name!r}; registered: {sorted(POWER_BACKENDS)}"
        )
    return POWER_BACKENDS[name]()
