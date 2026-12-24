"""RAPL package energy from Linux powercap (SPEC-LIFECYCLE-001 Q8); see ``power`` for access notes."""

from collections.abc import Callable
from pathlib import Path

from spectramr.exports.bench.power import register_power_backend
from spectramr.exports.bench.power_sampler import (
    CounterBackend,
    SensorUnavailableError,
    WrappingCounter,
)

RAPL_ROOT = Path("/sys/class/powercap")
_UJ_PER_J = 1e6


@register_power_backend("rapl")
class RaplBackend(CounterBackend):
    """Sum of every ``intel-rapl:N`` package zone's ``energy_uj``, wrap-corrected.

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side sysfs reads every 50 ms for the window.
    """

    def _open(self) -> Callable[[], float]:
        zones = sorted(p for p in RAPL_ROOT.glob("intel-rapl:[0-9]*") if p.name.count(":") == 1)
        if not zones:
            raise SensorUnavailableError(
                f"no intel-rapl zones under {RAPL_ROOT}: no RAPL powercap here"
            )
        counters = []
        for zone in zones:
            try:
                max_range = float((zone / "max_energy_range_uj").read_text())
                float((zone / "energy_uj").read_text())
            except PermissionError as exc:
                raise SensorUnavailableError(
                    f"{zone / 'energy_uj'} is not readable ({exc.strerror}); kernel >= 5.10 "
                    "restricts RAPL to root, grant a+r on the powercap files or run as root"
                ) from exc
            except (OSError, ValueError) as exc:
                raise SensorUnavailableError(f"RAPL zone {zone.name} unreadable: {exc}") from exc
            counters.append((zone / "energy_uj", WrappingCounter(max_range)))

        def read_joules() -> float:
            return sum(c.update(float(f.read_text())) for f, c in counters) / _UJ_PER_J

        return read_joules
