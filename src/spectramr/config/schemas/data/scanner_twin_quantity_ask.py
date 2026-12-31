"""What ``spectramr_io`` is asked of ``data.scanner_twin.item: quantity`` when a config is loaded: each scan
is taken once, noise-free and coarse, of a patient of each class at each field, so that whatever the
library refuses is raised here in its own words."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    class_row,
    class_spec,
    drawn_fields,
)
from spectramr.config.schemas.data.scanner_twin_grid import fov_of
from spectramr.core.quantity_motion import elastography, wave_of
from spectramr.core.quantity_scan import Shot, library, scan_of, sequence_of, written
from spectramr.core.quantity_spectra import take_spectra

__all__ = ["ask_library"]

#: The grid of the patients that are asked with; the values of the tissue do not depend on it.
_COARSE = 16
#: A depot of cells is smaller than a cell of that grid.
_FINER = {"fluorine": 64}


def _take(config: Any, patients: Any, spec: Any, protocol: Any, field_t: float, fov: Any) -> None:
    scan = config.quantity.scan
    n = config.matrix
    if spec.pathology == "healthy":  # a small lesion needs the cells of the scan itself
        n = min(_FINER.get(scan.kind, _COARSE), n)
    grid = {"fov_mm": fov, "field_t": field_t}
    maps = patients.render_patient(spec, matrix=n, **grid)
    engine = library("scanner_twin", "ScannerCondition")
    sequence = None
    if scan.kind != "spectra":
        text = written(protocol, scan, (n, n), maps.fov_mm, maps.slice_mm)
        sequence = sequence_of(text, protocol)
    shot = Shot(
        scan, protocol, maps, engine.ScannerCondition(field_t, 1, coil_seed=0),
        sequence, (n, n), 0, None, spec,
    )  # fmt: skip
    if scan.kind == "spectra":
        take_spectra(shot)
        return
    if scan.kind != "elastography":
        taken = scan_of(scan.kind).take(shot)
        if config.quantity.target in taken.truth:
            taken.analysis(taken.kspace)
        return
    # The wave needs the cells of the real grid, the scan of it does not.
    wave = wave_of(scan, patients.render_patient(spec, matrix=config.matrix, **grid), 0)
    still = maps.pd.new_zeros(maps.pd.shape)
    elastography(shot, replace(wave, displacement_um=0j * still, storage=still, loss=still))


def ask_library(config: Any) -> None:
    """Raise what the library refuses of the scans of ``config``."""
    patients = library("patient_twin", "Disease", "PatientSpec", "render_patient")
    for name in config.patients:
        anatomy, spec = class_row(name)[0], class_spec(patients, name)
        for field_t in drawn_fields(config):
            for protocol in config.protocol_of[anatomy]:
                where = f"protocols.{protocol} (item: quantity), {name} at {field_t:g} T"
                try:
                    row = config.protocols[protocol]
                    _take(config, patients, spec, row, field_t, fov_of(config, anatomy))
                except ValueError as exc:
                    raise ValueError(f"scanner_twin.{where}: {exc}") from exc
