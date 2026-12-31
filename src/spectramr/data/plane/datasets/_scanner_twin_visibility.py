"""The lesion's contrast-to-noise ratio in every protocol of an anatomy. All data is SIMULATED."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.metrics.lesion_visibility import lesion_core
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin, prepared
from spectramr.data.plane.datasets._scanner_twin_gridding import gridded
from spectramr.data.plane.datasets._scanner_twin_library import twin_library
from spectramr.data.plane.datasets._scanner_twin_play import engine_options, play_clean
from spectramr.data.plane.datasets._scanner_twin_targets import (
    low_pass,
    on_grid,
    pooled,
    visibility,
)
from spectramr.data.plane.datasets._scanner_twin_tissue import tissue_prepared
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["protocol_visibility"]


def protocol_visibility(scanner: Any, patient_class: str, maps: Any) -> dict[str, float]:
    """The lesion's contrast-to-noise ratio in every protocol of the anatomy, on a
    :class:`TwinScanner` without field errors; empty for a patient without a lesion.

    In the trunk the lesion is compared with the same place in the same patient without it."""
    if not maps.lesion.any():
        return {}
    twin = twin_library()[1]
    anatomy, field_t = scanner.classes[patient_class][0], maps.field_t
    presets = [s for k, s in scanner.config.scanners.items() if scanner.field_t(k) == field_t]
    plain = max(
        (
            twin.ScannerCondition(
                field_t, 1, coil_seed=None, snr0=s.snr0[anatomy], snr0_field_t=s.snr0_field_t,
                noise_crossover_t=s.noise_crossover_t,
            )
            for s in presets
        ),
        key=lambda condition: condition.snr0_at_3t,
    )  # fmt: skip
    healthy = None
    if ANATOMIES[anatomy].against_healthy:
        healthy = healthy_twin(maps, scanner.patient_library(), scanner.config)
    found = {}
    for protocol in scanner.config.protocol_of[anatomy]:
        image, noise = _image(scanner, anatomy, protocol, maps, plain)
        if healthy is None:
            found[protocol] = float(visibility(maps, image, noise))
        else:
            change = image - _image(scanner, anatomy, protocol, healthy, plain)[0]
            core = lesion_core(pooled(maps, maps.lesion))
            found[protocol] = float((change * core).sum() / core.sum().clamp_min(1) / noise)
    return found


def _image(scanner: Any, anatomy: str, protocol: str, maps: Any, plain: Any) -> tuple[Any, Any]:
    """The noise-free image at the acquired resolution, and the noise of one of its pixels."""
    twin, n = twin_library()[1], scanner.config.matrix
    row, m = scanner.config.protocols[protocol], scanner.acquired(protocol)
    maps, condition = prepared(
        scanner.config, row, maps, plain, partial(tissue_prepared, scanner, anatomy, protocol)
    )
    if row.closed_form and scanner.config.spin_physics is None:
        seq = scanner.full_sequence(anatomy, protocol, maps.slice_mm)[1]
        scan = twin.scan(seq, maps, condition, noise_seed=None)
        kspace, std, k = on_grid(scan.kspace, scan.line_index, n), scan.noise_std, n
    else:
        k = n if row.file is None else m
        code = scanner.encoded(anatomy, protocol, maps.slice_mm, k, whole=True)[1]
        offset = 0.0 if row.pulses is None else row.pulses.slice_offset_mm
        played = play_clean(code, maps, condition, k, offset, engine_options(scanner.config, row))
        kspace, _ = gridded(
            played.signal, code, k, n, tuple(map(float, maps.fov_mm)), recon=row.recon
        )
        std = float(played.noise_std[0])
    # Larger voxels, fewer samples: the noise of the acquired matrix at the same dwell.
    noise = torch.as_tensor(std * pair(m)[0] / pair(k)[0], dtype=torch.float32)
    return ifft2c(low_pass(kspace, m)).abs(), noise
