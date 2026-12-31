"""``scanners.*.receive`` and ``session_drift`` of one input scan, as fields of the library's
``ScannerCondition`` with the seeds of that scan. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_receive import Received, received_of
from spectramr.config.schemas.data.scanner_twin_session_drift import drift_options
from spectramr.config.schemas.data.scanner_twin_snr import snr_row
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "SessionDrift", "differs", "heard", "receiver_facts", "receiver_of", "session_drift",
    "with_echo_shift",
]  # fmt: skip


def receiver_of(preset: Any) -> Received | None:
    """The library's objects of ``preset.receive``, without the seeds of a scan."""
    return None if preset.receive is None else received_of(preset.receive)


def differs(receive: Received | None) -> bool:
    """Whether two repetitions of a scan differ by more than their white noise."""
    if receive is None:
        return False
    return receive.interference is not None or (
        receive.echo is not None and receive.echo.per_repeat
    )


def heard(scanner: Any, receive: Received | None, noise_seed: int, scan_seed: int) -> Any:
    """The condition ``scanner`` with what the receiver adds to the samples of one repetition: its band, the
    interference and the random phase. ``noise_seed`` is of the repetition, ``scan_seed`` of all of them."""
    if receive is None:
        return scanner
    outside, echo = receive.interference, scanner.echo
    if outside is not None:
        outside = replace(outside, seed=derived_seed(noise_seed, "interference"))
    if receive.echo is not None and receive.echo.phase_seed is not None:
        seed = noise_seed if receive.echo.per_repeat else scan_seed
        shift = (0.0, 0.0, 0.0) if echo is None else echo.shift
        echo = replace(receive.echo, shift=shift, phase_seed=derived_seed(seed, "echo_phase"))
    return replace(scanner, receive_band=receive.band, interference=outside, echo=echo)


def with_echo_shift(scanner: Any, receive: Received | None) -> Any:
    """``scanner`` with the place of the echo, which the play needs; its phase is of :func:`heard`."""
    if receive is None or receive.echo is None or not any(receive.echo.shift):
        return scanner
    return replace(scanner, echo=replace(receive.echo, phase_seed=None, per_repeat=False))


class SessionDrift(NamedTuple):
    """``drift`` of the library and the hours at which the scans of the session start; ``scan``: which
    of them this is, None outside a session."""

    drift: Any
    start_h: float
    apart_h: float
    scan: int | None = None

    def _now(self, scanner: Any) -> Any:
        """``scanner`` on a uniform field at the start of the scan."""
        library = part("scanners.*.session_drift", "scanner_session", ("session",))
        times = [self.start_h + i * self.apart_h for i in range(self.scan + 1)]
        # On a uniform field: the library adds the drift of every scan up to this one to what it is given.
        return library.session(replace(scanner, b0_hz=0.0), times, self.drift)[0][-1]

    def change_hz(self, scanner: Any) -> float:
        """How far the field moved since the shim."""
        return 0.0 if self.scan is None else float(self._now(scanner).b0_hz)

    def of(self, scanner: Any) -> Any:
        """``scanner`` as it is at the start of the scan."""
        if self.scan is None:
            return scanner
        now = self._now(scanner)
        return replace(now, b0_hz=scanner.b0_hz + now.b0_hz if now.b0_hz else scanner.b0_hz)


def session_drift(row: Any, gen: torch.Generator) -> SessionDrift | None:
    """``preset.session_drift`` with a walk that ``gen`` draws; without the block nothing is drawn."""
    if row is None:
        return None
    library = part("scanners.*.session_drift", "scanner_session", ("SessionDrift",))
    seed = int(torch.randint(0, 2**62, (1,), generator=gen))
    drift = library.SessionDrift(**drift_options(row), seed=seed)
    return SessionDrift(drift, row.start_minutes / 60, row.minutes_apart / 60)


def receiver_facts(config: Any) -> dict[str, Any]:
    """What the named noise levels of the scanners stand on; empty without one. The blocks themselves
    are recorded with their scanner."""
    named = {n: s.snr_preset for n, s in config.scanners.items() if s.snr_preset is not None}
    if not named:
        return {}
    return {
        "snr_presets": {n: {"name": name, **asdict(snr_row(name))} for n, name in named.items()}
    }
