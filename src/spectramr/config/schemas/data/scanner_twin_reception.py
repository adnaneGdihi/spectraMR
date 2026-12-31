"""What the receiver and the reconstruction of a measured scan leave in its data: the options of
``item: scan`` that bring a simulated scan to it."""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr.config.schemas.data.scanner_twin_coils import coil_count
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_trajectories import steps_ky

__all__ = ["check_coupling", "check_covariance", "check_reception", "complex_rows"]

Matrix = list[list[tuple[float, float]]]
#: The measured M4Raw matrix of four coils, ``infrastructure/physics/m4raw_noise.py``.
COMMITTED = "committed_m4raw"
#: The library reads ``snr_exponent`` above this field (T).
SNR_EXPONENT_FROM_T = 3.0


def complex_rows(rows: Matrix) -> np.ndarray:
    """``coils.noise_covariance`` or ``coil_coupling``, rows of ``[real, imaginary]``, as a complex matrix."""
    return np.array([[complex(*entry) for entry in row] for row in rows])


def _square(key: str, rows: Matrix) -> np.ndarray:
    if any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{key} must be square")
    return complex_rows(rows)


def check_coupling(rows: Matrix | None) -> Matrix | None:
    if rows is not None:
        key = "scanner_twin.scanners.*.coils.coil_coupling"
        if not rows or np.linalg.cond(_square(key, rows)) > 1e6:
            raise ValueError(f"{key} is singular: some coils would receive nothing of their own")
    return rows


def check_covariance(rows: Matrix | str | None) -> Matrix | str | None:
    """A covariance of mean variance 1, so that ``snr0`` keeps its meaning. A named source is
    scaled to it where it is read."""
    if rows is None or isinstance(rows, str):
        return rows
    key = "scanner_twin.scanners.*.coils.noise_covariance"
    matrix = _square(key, rows)
    if not np.allclose(matrix, matrix.conj().T, atol=1e-6):
        raise ValueError(f"{key} must equal its conjugate transpose")
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError(f"{key} must be positive definite")
    if abs(np.trace(matrix).real / len(rows) - 1) > 1e-2:
        raise ValueError(f"{key} must have a mean diagonal of 1: snr0 sets the size of the noise")
    return rows


def _check_head_offset(config: Any, key: str, scanner: Any) -> None:
    ranges = scanner.head_offset_mm
    if not ranges or any(low > high for low, high in ranges.values()):
        raise ValueError(f"{key} needs x or y with low <= high, got {ranges}")
    if any(patient.split("/")[0] != "brain" for patient in config.patients):
        raise ValueError(f"{key} moves heads alone: every patient must be brain/...")
    # The field of either is drawn on the grid, not on the head.
    if config.diffusion_tensor or config.fibres is not None:
        raise ValueError(f"{key} is not simulated with diffusion_tensor or fibres")


def _check_sizes(key: str, scanner: Any, coils: int) -> None:
    """Each table of ``scanner`` with a row for a coil has one for each of its ``coils``."""
    covariance = scanner.coils.noise_covariance
    tables = {
        "coils.noise_covariance": range(4) if covariance == COMMITTED else covariance,
        "coils.coil_coupling": scanner.coils.coil_coupling,
        "digitiser.coil_gain": scanner.digitiser and scanner.digitiser.coil_gain,
    }
    for name, rows in tables.items():
        if rows is not None and len(rows) != coils:
            raise ValueError(f"{key}.{name} needs {coils} rows, one a coil")


def check_reception(config: Any) -> None:
    """Refuse combinations of ``data.scanner_twin`` that have no meaning or no simulation."""
    for name, row in config.protocols.items():
        key = f"scanner_twin.protocols.{name}"
        if row.acquired_lines is not None and row.acquired_lines > pair(config.matrix)[0]:
            raise ValueError(
                f"{key}.acquired_lines {row.acquired_lines} is above matrix {config.matrix}"
            )
        for option in ("acquired_lines", "echo_shift"):
            if getattr(row, option) and (row.matrix is not None or not steps_ky(row)):
                raise ValueError(f"{key}.{option} is not simulated with matrix, file, radial or spiral")
    for name, scanner in config.scanners.items():
        if scanner.head_offset_mm is not None:
            _check_head_offset(config, f"scanner_twin.scanners.{name}.head_offset_mm", scanner)
        _check_sizes(f"scanner_twin.scanners.{name}", scanner, coil_count(config, name))
        high = scanner.draw and scanner.draw.field_t
        largest = high.high if high else scanner.field_t or config.field_t
        if scanner.snr_exponent is not None and largest <= SNR_EXPONENT_FROM_T:
            raise ValueError(
                f"scanner_twin.scanners.{name}.snr_exponent is read above "
                f"{SNR_EXPONENT_FROM_T:g} T, and its field is {largest:g} T"
            )
        key, coils = f"scanner_twin.scanners.{name}.coils", scanner.coils
        default = type(coils).model_fields["maps_acs_lines"].default
        if coils.maps == "exact" and coils.maps_acs_lines != default:
            raise ValueError(f"{key}.maps_acs_lines is read with maps: espirit alone")
        if coils.maps == "espirit" and coils.map_phase != "first_coil":
            raise ValueError(
                f"{key}.maps: espirit gives phases relative to coil 0: set map_phase: first_coil"
            )
