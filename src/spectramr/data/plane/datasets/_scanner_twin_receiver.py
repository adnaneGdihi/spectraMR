"""The receiver of a scan: the noise its coils share, their coupling and the converter, all by
``spectramr_io``. All data is SIMULATED.

A scan is played by coils that know nothing of each other. The noise-free samples then go through
:func:`receive`, so a moving patient or a slab needs no receiver of its own.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_reception import complex_rows
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._twin_generators import derived_seed
from spectramr.infrastructure.physics.coil_noise_model import noise_covariance_matrix

__all__ = [
    "alone", "as_received", "coil_matrices", "converter", "for_scan", "noise_factor", "noise_level",
    "receive",
]  # fmt: skip

_ALONE = {"noise_covariance": None, "coil_coupling": None}
#: What of the scanner a play leaves to :func:`receive`.
_RECEIVER = (*_ALONE, "receive_band", "interference", "echo")


def _library(*names: str) -> Any:
    return part("scanners.*.coils", "reception", names)


@cache
def _covariance(source: str | tuple) -> tuple[tuple[complex, ...], ...]:
    """The rows of ``coils.noise_covariance``; a named matrix is scaled to a mean diagonal of 1."""
    if isinstance(source, str):
        matrix = np.asarray(noise_covariance_matrix(source))
        matrix = matrix / (np.trace(matrix).real / len(matrix))
    else:
        matrix = complex_rows(list(source))
    return tuple(map(tuple, matrix.tolist()))


def coil_matrices(coils: Any) -> dict[str, Any]:
    """What ``coils`` sets of the library's ``ScannerCondition``; empty for coils without either."""
    shared, mixed = coils.noise_covariance, coils.coil_coupling
    if shared is not None:
        shared = _covariance(shared if isinstance(shared, str) else tuple(map(tuple, shared)))
    if mixed is not None:
        mixed = tuple(map(tuple, complex_rows(mixed).tolist()))
    out = {"noise_covariance": shared, "coil_coupling": mixed}
    return {name: rows for name, rows in out.items() if rows is not None}


def noise_factor(coils: Any) -> np.ndarray | None:
    """``F`` with ``F F^H`` the covariance of the noise received, for white noise of unit size; None:
    the noise stays white."""
    given = coil_matrices(coils)
    factor = None
    if (rows := given.get("noise_covariance")) is not None:
        factor = _library("covariance_factor").covariance_factor(rows)
    if (rows := given.get("coil_coupling")) is not None:
        factor = np.array(rows) if factor is None else np.matmul(np.array(rows), factor)
    return factor


def noise_level(coils: Any) -> float:
    """The root mean square size over the coils of the noise received, of white noise of size 1."""
    if coils.coil_coupling is None:
        return 1.0  # a covariance has a mean diagonal of 1
    factor = noise_factor(coils)
    return math.sqrt(float(np.square(np.abs(factor)).sum()) / len(coils.coil_coupling))


def alone(condition: Any) -> Any:
    """``condition`` with coils that neither couple nor share noise."""
    target = condition.target and replace(condition.target, **_ALONE)
    return condition._replace(scanner=replace(condition.scanner, **_ALONE), target=target)


def as_received(scanner: Any, values: Any) -> Any:
    """``values`` ``[coil, ...]``, samples or maps, as the coupling of ``scanner`` leaves them."""
    if values is None or scanner.coil_coupling is None:
        return values
    return _library("coupled").coupled(scanner, values)


def converter(row: Any) -> Any:
    """The library's ``Digitiser`` of a preset's ``digitiser``, or None. The clock of a scan is drawn by
    :func:`for_scan`."""
    if row is None:
        return None
    library = part("scanners.*.digitiser", "digitiser", ("Digitiser", "digitise"))
    gains = row.coil_gain and tuple(complex(*g) for g in row.coil_gain)
    return library.Digitiser(
        row.bits, row.fill, row.oversampling, gain=row.gain, coil_gain=gains, cubic=row.cubic,
        clock_jitter_ps=row.clock_jitter_ps, carrier_mhz=row.carrier_mhz, jitter_seed=0,
    )  # fmt: skip


def for_scan(digitiser: Any, noise_seed: int) -> Any:
    """``digitiser`` with the clock errors of the scan whose noise ``noise_seed`` draws."""
    if digitiser is None or not digitiser.clock_jitter_ps:
        return digitiser
    return replace(digitiser, jitter_seed=derived_seed(noise_seed, "clock_jitter"))


def receive(
    scan: Any, seq: Any, scanner: Any, digitiser: Any, noise_seed: int,
    noisy: Callable[[], torch.Tensor],
) -> torch.Tensor:  # fmt: skip
    """The samples ``scan.signal`` of a play of ``seq`` by coils :func:`alone`, as ``scanner`` and
    ``digitiser`` deliver them. ``noisy`` gives them with white noise, for coils that are independent."""
    digitiser = for_scan(digitiser, noise_seed)
    if all(getattr(scanner, name) is None for name in _RECEIVER):
        signal = noisy()
        if digitiser is None:
            return signal
        library = part("scanners.*.digitiser", "digitiser", ("digitise",))
        return library.digitise(signal, digitiser, float(scan.noise_std[0]))[0]
    through = _library("with_reception").with_reception("signal")(lambda *_, **__: scan)
    return through(seq, None, replace(scanner, digitiser=digitiser), noise_seed=noise_seed).signal
