"""A measured scan's own sequence played through the simulated scanner, beside the measured data.

The object is a phantom of discs or a seeded patient the user names. Nothing is fitted to the
measured scan: one gain puts both on one scale, and :data:`NOT_MODELLED` lists what the comparison
leaves out. The simulated side is SIMULATED data.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.data.measured_scan import MeasuredScan, on_axes
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["NOT_MODELLED", "PHANTOMS", "ScannerOptions", "compare", "patient_maps", "phantom_maps", "simulate"]  # fmt: skip

_USER = "replaying a scan"
#: Cells per voxel along each axis of the simulated object.
OVERSAMPLE = 2

#: Assumed values, not those of any real phantom.
PHANTOMS: Mapping[str, list[dict[str, Any]]] = {
    "disc": [{"center_mm": [0, 0], "radius_mm": 70, "t1_ms": 300, "t2_ms": 200, "pd": 1.0}],
}

NOT_MODELLED = (
    "the scanned object: its shape, position, T1, T2 and proton density are not known here",
    "the scanner's B0 map, B1 map, coil sensitivity and gain; the simulated ones are uniform",
    "the noise level of the receiver: the simulated one is the library's assumption",
    "gradient delays, eddy currents and gradient nonlinearity",
    "RF pulse shape in time (each pulse is one rotation), pulse frequency offsets",
    "variation of the object through the slice",
    "magnetisation transfer, exchange, flow, anisotropic diffusion, T2*",
    "receiver filter and digitiser",
    "the sign of the scanner's axes: the measured image may be mirrored",
)


@dataclass(frozen=True)
class ScannerOptions:
    """What is known of the scanner and off by default, as ``ScannerCondition`` takes it.
    ``min_amplitude`` is the engine's: smaller coherences are left out, which a long train needs."""

    b0_axis: str = "z"
    concomitant: bool = False
    slice_profile: str = "uniform"
    min_amplitude: float = 1e-4

    def left_out(self) -> list[str]:
        """What these options leave out, on top of :data:`NOT_MODELLED`."""
        out = [] if self.concomitant else ["concomitant fields (concomitant is off)"]
        if self.slice_profile == "uniform":
            out.append("the slice profile (slice_profile is uniform)")
        return out


def phantom_maps(phantom: str, scan: MeasuredScan, device: torch.device) -> Any:
    """Discs on the scan's grid: a name of :data:`PHANTOMS` or a JSON file with such a list. Later
    discs cover earlier ones; ``center_mm`` is ``(y, x)``."""
    if phantom in PHANTOMS:
        discs = PHANTOMS[phantom]
    elif Path(phantom).is_file():
        discs = json.loads(Path(phantom).read_text())
    else:
        raise ValueError(f"no phantom {phantom!r}: a file, or one of {sorted(PHANTOMS)}")
    library = extension_submodule(_USER, "tissue_maps", ("TissueMaps",))
    cells = [n * OVERSAMPLE for n in scan.matrix]
    # Voxel n // 2 is centred on the isocentre, as in the k-space of the sequence.
    y, x = (
        ((torch.arange(c, device=device) + 0.5) / OVERSAMPLE - 0.5 - n // 2) * fov / n
        for c, n, fov in zip(cells, scan.matrix, scan.fov_mm, strict=True)
    )
    maps = {n: torch.zeros(cells, device=device) for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    labels = torch.zeros(cells, dtype=torch.uint8, device=device)
    for i, disc in enumerate(discs, start=1):
        if set(disc) != {"center_mm", "radius_mm", "t1_ms", "t2_ms", "pd"}:
            raise ValueError(
                f"disc {i}: needs center_mm, radius_mm, t1_ms, t2_ms and pd; got {sorted(disc)}"
            )
        cy, cx = disc["center_mm"]
        inside = (y[:, None] - cy) ** 2 + (x[None] - cx) ** 2 <= disc["radius_mm"] ** 2
        for name in ("t1_ms", "t2_ms", "pd"):
            maps[name].masked_fill_(inside, float(disc[name]))
        labels.masked_fill_(inside, i)
    return library.TissueMaps(
        **maps, labels=labels, lesion=torch.zeros_like(labels), adc_known=False,
        field_t=scan.field_t, fov_mm=scan.fov_mm, slice_mm=scan.slab_mm,
        label_names=("air", *(f"disc {i + 1}" for i in range(len(discs)))),
        record={"phantom": phantom, "discs": discs, "status": "assumption"}, oversample=OVERSAMPLE,
    )  # fmt: skip


def patient_maps(
    anatomy: str, pathology: str, seed: int, scan: MeasuredScan, device: torch.device
) -> Any:
    """A seeded patient at the scan's field, one slice taken as uniform through the scan's slab."""
    library = extension_submodule(_USER, "patient_twin", ("render_patient", "PatientSpec"))
    maps = library.render_patient(
        library.PatientSpec(anatomy, pathology, seed), matrix=scan.matrix, fov_mm=scan.fov_mm,
        field_t=scan.field_t, oversample=OVERSAMPLE, device=device,
    )  # fmt: skip
    return replace(maps, slice_mm=scan.slab_mm)


def simulate(scan: MeasuredScan, maps: Any, options: ScannerOptions, noise_seed: int | None) -> Any:
    """The library's ``Played`` of the scan's sequence through ``maps``, one uniform coil."""
    twin = extension_submodule(_USER, "scanner_twin", ("play", "ScannerCondition"))
    errors = None
    if options.slice_profile != "uniform":
        kinds = extension_submodule(_USER, "scanner_errors", ("ScannerErrors",))
        errors = kinds.ScannerErrors(slice_profile=options.slice_profile)
    scanner = twin.ScannerCondition(
        scan.field_t, 1, coil_seed=None, b0_axis=options.b0_axis, concomitant=options.concomitant,
        errors=errors,
    )  # fmt: skip
    return twin.play(
        scan.code.sequence, maps, scanner, matrix=scan.matrix, noise_seed=noise_seed,
        min_amplitude=options.min_amplitude,
    )  # fmt: skip


def _magnitude(kspace: torch.Tensor) -> torch.Tensor:
    return ifft2c(kspace).abs().square().sum(1).sqrt()


def _describe(kspace: torch.Tensor, scan: MeasuredScan) -> dict[str, Any]:
    """Numbers of one side alone, per image."""
    size = kspace.abs().square().sum(1).sqrt()
    n, (ny, nx) = len(size), scan.matrix
    peak = size.flatten(1).max(1)
    image = _magnitude(kspace)
    # A corner of the image is taken as empty.
    level = image.flatten(1).quantile(0.99, dim=1)
    c = max(2, min(ny, nx) // 10)
    noise = image[:, :c, :c].square().mean((1, 2)).sqrt()
    table = torch.stack(
        [peak.values / peak.values[0], peak.indices // nx - ny // 2, peak.indices % nx - nx // 2,
         level / noise]
    ).cpu()  # fmt: skip
    return {
        "peak_over_first_image": [round(v, 4) for v in table[0].tolist()],
        "peak_offset_grid_steps_yx": [[int(table[1, i]), int(table[2, i])] for i in range(n)],
        "signal_over_corner_noise": [round(v, 1) for v in table[3].tolist()],
    }


def compare(scan: MeasuredScan, simulated: torch.Tensor) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(arrays, numbers)``: both sides on the sequence's axes, the simulated one times ``gain``."""
    if simulated.shape != scan.signal.shape:
        raise ValueError(
            f"simulated {tuple(simulated.shape)}, measured {tuple(scan.signal.shape)} "
            "(coil, sample)"
        )
    measured, sampled = on_axes(scan.signal.to(simulated.device), scan)
    made, _ = on_axes(simulated, scan)
    a, b = measured.abs(), made.abs()
    # Equal energy, not a least-squares fit: the peaks of the two sides need not coincide.
    gain = (a.square().sum() / b.square().sum()).sqrt()
    made = made * gain
    images = [_magnitude(k) for k in (measured, made)]
    arrays = {
        "measured_kspace": measured, "simulated_kspace": made, "sampled": sampled,
        "measured_image": images[0], "simulated_image": images[1],
    }  # fmt: skip
    difference = (a - b * gain).square().sum().sqrt() / a.square().sum().sqrt()
    numbers = {
        "readouts": len(scan.image_of),
        "samples_per_readout": len(scan.code.k) // len(scan.image_of),
        "images": len(measured),
        "ordered_by": scan.ordered_by,
        "read_axis": scan.read_axis,
        "gain": float(gain),
        "kspace_magnitude_difference": float(difference),
        "measured": _describe(measured, scan),
        "simulated": _describe(made, scan),
    }
    return {k: v.cpu() for k, v in arrays.items()}, numbers
