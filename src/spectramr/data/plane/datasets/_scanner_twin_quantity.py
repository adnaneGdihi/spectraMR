"""The ``quantity`` item: one slice scanned for another nucleus, for its stiffness, heat or gas, and the
images or the map a network learns from it. ``core.quantity_scan`` calls the library. All data is
SIMULATED."""

from __future__ import annotations

import json
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_quantity import QUANTITIES
from spectramr.core.quantity_scan import Shot, scan_of, sequence_of, written
from spectramr.core.quantity_spectra import closed_readout
from spectramr.data.plane.datasets._scanner_twin_averages import averaged_snr
from spectramr.data.plane.datasets._scanner_twin_body import prepared, spec_of
from spectramr.data.plane.datasets._scanner_twin_carried import total_b0
from spectramr.data.plane.datasets._scanner_twin_frames import frame_mask
from spectramr.data.plane.datasets._scanner_twin_image_series import ImagesScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_play import coils_of
from spectramr.data.plane.datasets._scanner_twin_quantity_spectra import spectra_keys
from spectramr.data.plane.datasets._scanner_twin_series import without_errors
from spectramr.data.plane.datasets._scanner_twin_targets import pooled, unit_coils, unshaded
from spectramr.data.plane.datasets._twin_generators import derived_seed
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["QuantityScanner", "quantity_item"]


class QuantityScanner(ImagesScanner):
    def __init__(self, config: Any, *, serves_kspace: bool = False) -> None:
        super().__init__(config, serves_kspace=serves_kspace)
        self.fixed_coils = True

    def images(self) -> int:
        return self.config.quantity.scan.images

    def full_sequence(self, anatomy: str, protocol: str, slice_mm: float) -> tuple[str, Any]:
        """The sequence of the scan, of its first image where they differ."""
        if (key := (anatomy, protocol)) not in self._full:
            row, scan = self.config.protocols[protocol], self.config.quantity.scan
            n = pair(self.config.matrix)
            if QUANTITIES[scan.kind].spectra:
                self._full[key] = closed_readout(row, scan, n)
                return self._full[key]
            try:
                text = written(row, scan, n, fov_of(self.config, anatomy), slice_mm)
                self._full[key] = text, sequence_of(text, row)
            except ValueError as exc:
                raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
        return self._full[key]

    def reads_timeline(self, protocol: str) -> bool:
        return True

    def stamp(self, protocol: str) -> dict[str, Any]:
        row, scan = self.config.protocols[protocol], self.config.quantity.scan
        return {"scan": scan.kind, "images": scan.images, "tr_ms": row.tr_ms}

    def samples_lines(self, protocol: str) -> bool:
        return False


@register_item_kind("quantity", scanner=QuantityScanner)
def quantity_item(
    scanner: QuantityScanner, *, protocol: str, patient_class: str, preset: str,
    patient_seed: int, item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` ``[K, H, W]``: the magnitudes of the images, or for a map what shows it (a phase, a
    spectrum); ``target`` the images without what ``corrects`` names, or the map. With
    ``data.domain.output: kspace`` both are coil k-space ``[C, H, W, I]``. ``docs/scanner_twin.rst``
    lists every key."""
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    row, play, n = config.quantity, config.protocols[protocol], config.matrix
    maps = scanner.render(patient_class, patient_seed, volunteer, preset)
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(gen, maps, preset, anatomy, coil_seed)
    maps, condition = prepared(config, play, maps, condition)
    shot = Shot(
        row.scan, play, maps, averaged_snr(condition.scanner, play.averages),
        scanner.full_sequence(anatomy, protocol, maps.slice_mm)[1], pair(n),
        derived_seed(patient_seed, "quantity"), noise_seed, spec_of(maps, config)[0],
    )  # fmt: skip
    inside = pooled(maps, (maps.pd > 0).float()) >= 0.5
    b0 = torch.as_tensor(total_b0(condition), dtype=torch.float32, device=maps.pd.device)
    common = {
        "map_mask": inside.float(),
        "lesion_mask": pooled(maps, maps.lesion),
        "b0_hz": pooled(maps, b0.expand(maps.pd.shape)),
        "b_values": maps.pd.new_zeros(()),
    }
    if QUANTITIES[row.scan.kind].spectra:
        return spectra_keys(shot, common)
    take = scan_of(row.scan.kind).take
    taken, images = take(shot), row.scan.images
    mask = frame_mask(lines, images, n, taken.kspace.device)
    measured = taken.kspace * mask[:, None]
    coils, bias = coils_of(condition.scanner, n), None
    if condition.shaded:
        coils, bias = unit_coils(coils)

    def combined(kspace: torch.Tensor) -> torch.Tensor:  # [I, C, H, W] -> [I, H, W], complex
        return (coils.conj() * ifft2c(kspace)).sum(1)

    seen = combined(measured)
    observed = seen.abs()
    scale = HEADROOM * observed.amax()
    served = common | taken.truth
    if row.target == "series":
        clean = dict(
            zip(
                ("maps", "scanner"),
                without_errors(maps, shot.scanner, config.corrects),
                strict=True,
            )
        )
        wanted = take(shot._replace(noise_seed=None, **clean)).kspace
        image, target = observed / scale, combined(wanted).abs() / scale
        if bias is not None and "receive_bias" in config.corrects:
            target = unshaded(target, bias)
    else:
        image = observed / scale if taken.look is None else taken.look(seen, scale)
        target = taken.truth[row.target]
        found = taken.analysis(measured).get(row.target, torch.zeros_like(target))
        served["input_estimate"] = torch.nan_to_num(found.float(), 0.0, 0.0, 0.0)
    if scanner.serves_kspace:  # a volume whose slices are the images, each with its own lines
        kspace = measured.movedim(0, -1) / scale
        served |= {
            "input": kspace,
            "measured_kspace": kspace,
            "target": wanted.movedim(0, -1) / scale,
            "mask": mask.movedim(0, -1)[None],
            "sensitivity_complex": coils[..., None].expand(*coils.shape, images),
            "lesion_mask": common["lesion_mask"][..., None].expand(1, n, n, images),
        }
    else:
        served |= {
            "input": image,
            "target": target,
            "contrast_kspace": measured / scale,
            "contrast_mask": mask,
            "sensitivity_complex": coils,
        }
    return served | {
        "image_axis": scale.new_tensor(taken.axis),
        "scale": scale,
        "metadata": {"quantity": json.dumps(taken.facts, sort_keys=True, default=list)},
    }
