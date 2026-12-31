"""The target of ``data.scanner_twin.target_scan``: the patient of the input on a second, clean scanner
at another field. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_preset import ScannerTwinPresetSchema
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_draws import view_of
from spectramr.data.plane.datasets._scanner_twin_place import placed

__all__ = ["target_scan_image"]


def _clean_scanner(scanner: Any, preset: str, field_t: float) -> Any:
    """``scanner`` whose ``preset`` is a scanner without errors at ``field_t``, the head at the place
    it has in the input."""
    own = scanner.config.scanners[preset]
    clean = ScannerTwinPresetSchema(
        field_t=field_t, snr0=own.snr0, acceleration=1.0, b0_hz_max=0.0, b1_range=(1.0, 1.0),
        head_offset_mm=own.head_offset_mm,
    )  # fmt: skip
    view = view_of(scanner, {preset: clean}, {})
    view.fixed_coils = True  # the input's protocols do not say whether the target needs coil maps
    return view


def target_scan_image(
    scanner: Any, protocol: str, *, patient_class: str, preset: str, patient_seed: int,
    noise_seed: int, coil_seed: int,
) -> torch.Tensor:  # fmt: skip
    """``[1, y, x]``: the noise-free magnitude of the target scan of the input ``protocol``."""
    row = scanner.config.target_scan
    anatomy, name = scanner.classes[patient_class][0], row.protocol_for[protocol]
    clean = _clean_scanner(scanner, preset, row.field_t)
    maps = clean.render(patient_class, patient_seed, None, preset)
    maps = placed(clean.config.scanners[preset], maps, noise_seed)
    condition = clean.condition(generator_from_seed(noise_seed), maps, preset, anatomy, coil_seed)
    # Only ``reference``, every line without noise, is read: one line is the cheapest input scan.
    centre = [pair(clean.acquired(name))[0] // 2]
    scan = clean.acquire(anatomy, name, maps, condition, centre, noise_seed)
    return scan.combine(scan.reference)
