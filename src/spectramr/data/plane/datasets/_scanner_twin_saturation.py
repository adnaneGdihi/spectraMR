"""The ``saturation`` item: one slice scanned with off-resonance saturation, a magnetisation transfer
pair or a CEST offset series, and the images or the map a network learns from it.
``spectramr_io.saturation_scan`` makes the scans. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_saturation_ask import readout_of
from spectramr.core.saturation_scan import library, pools_of, scan_of
from spectramr.core.saturation_vary import poses_of
from spectramr.data.plane.datasets._scanner_twin_body import prepared
from spectramr.data.plane.datasets._scanner_twin_carried import total_b0
from spectramr.data.plane.datasets._scanner_twin_conditions import input_errors
from spectramr.data.plane.datasets._scanner_twin_frames import frame_mask, received
from spectramr.data.plane.datasets._scanner_twin_image_series import ImagesScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_play import coils_of, engine_options
from spectramr.data.plane.datasets._scanner_twin_saturation_draw import scan_vectors
from spectramr.data.plane.datasets._scanner_twin_saturation_vary import varied_facts
from spectramr.data.plane.datasets._scanner_twin_series import REMOVABLE, without_errors
from spectramr.data.plane.datasets._scanner_twin_targets import pooled, unit_coils, unshaded
from spectramr.data.plane.datasets._twin_generators import derived_seed
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["SaturationScanner", "saturation_item"]


class SaturationScanner(ImagesScanner):
    def images(self) -> int:
        return self.config.saturation.scan.images


def _series(shared: torch.Tensor, images: int) -> torch.Tensor:
    """``shared`` ``[C, H, W]``, the same for every image, with the images as the last axis."""
    return shared[..., None].expand(*shared.shape, images)


def _contrasts(row: Any, weight: torch.Tensor, inside: torch.Tensor) -> dict[str, torch.Tensor]:
    """The maps the images ``weight`` ``[I, H, W]`` define, ``[1, H, W]``, 0 outside ``inside``."""

    def over(top: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
        some = inside & (bottom > 0)
        return torch.where(some, top / torch.where(some, bottom, 1.0), 0.0)

    found = {}
    if row.scan.kind == "magnetisation_transfer":
        found["mt_ratio"] = over(weight[:1] - weight[1:], weight[:1])
    if row.asymmetry_ppm is not None:
        d, reference = row.asymmetry_ppm, row.reference_ppm
        below, above, whole = (weight[row.scan.image_at(ppm)] for ppm in (-d, d, reference))
        found["asymmetry"] = over((below - above)[None], whole[None])
    return found


@register_item_kind("saturation", scanner=SaturationScanner)
def saturation_item(
    scanner: SaturationScanner, *, protocol: str, patient_class: str, preset: str,
    patient_seed: int, item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` ``[I, H, W]``, the magnitudes of the images; ``target`` the same without what
    ``corrects`` names, or one map ``[1, H, W]``. With ``data.domain.output: kspace`` both are coil
    k-space ``[C, H, W, I]``. ``docs/scanner_twin.rst`` lists every key."""
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    row, play, n = config.saturation, config.protocols[protocol], config.matrix
    maps = scanner.render(patient_class, patient_seed, volunteer, preset)
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(gen, maps, preset, anatomy, coil_seed)
    maps, condition = prepared(config, play, maps, condition)
    sequence = scanner.full_sequence(anatomy, protocol, maps.slice_mm)[1]
    seen = input_errors(condition, sequence, noise_seed)
    pools, readout = pools_of(maps, row), readout_of(config, play)
    scans = library("saturation_scan")
    acquire = scans.acquire_mt if row.scan.kind == "magnetisation_transfer" else scans.acquire_cest
    options = engine_options(config, play) | {"offset_mm": condition.offset_mm}

    def played(of: Any, by: Any, poses: dict[str, Any]) -> Any:
        return acquire(
            of, pools, by, readout=readout, noise_seed=None, **scan_of(scans, row), **poses,
            **options,
        )  # fmt: skip

    poses = poses_of(row, derived_seed(item_seed, "saturation.motion"))
    scan = wanted = played(maps, seen, poses)
    if (REMOVABLE | {"motion"}) & set(config.corrects):
        still = {} if "motion" in config.corrects else poses
        wanted = played(*without_errors(maps, seen, config.corrects), still)
    images, device = row.scan.images, scan.kspace.device
    mask = frame_mask(lines, images, n, device)
    std = float(scan.noise_std[0, 0])  # one readout, so one level
    signal = scan.kspace.transpose(0, 1)  # [C, I, H, W]
    noisy = received(signal.flatten(1), std, noise_seed, condition.digitiser)
    measured = noisy.view_as(signal).transpose(0, 1) * mask[:, None]
    coils, bias = coils_of(condition.scanner, n), None
    if condition.shaded:
        coils, bias = unit_coils(coils)

    def combined(kspace: torch.Tensor) -> torch.Tensor:  # [I, C, H, W] -> [I, H, W]
        return (coils.conj() * ifft2c(kspace)).sum(1).abs()

    observed = combined(measured)
    scale = HEADROOM * observed.amax()
    inside = pooled(maps, (maps.pd > 0).float()) >= 0.5
    found = _contrasts(row, wanted.weight, inside)
    found["bound_fraction"] = torch.where(inside, wanted.bound_fraction[None], 0.0)
    if row.target == "series":
        target = combined(wanted.kspace) / scale
        if bias is not None and "receive_bias" in config.corrects:
            target = unshaded(target, bias)
    else:
        target = found[row.target]
        # What the images say by the formula of the map; they say nothing of a bound fraction.
        estimate = _contrasts(row, observed, inside).get(row.target, torch.zeros_like(target))
        found["input_estimate"] = estimate.clamp(-1.0, 1.0)
    b0 = torch.as_tensor(total_b0(condition), dtype=torch.float32, device=device).expand(
        maps.pd.shape
    )
    lesion = pooled(maps, maps.lesion)
    if scanner.serves_kspace:  # a volume whose slices are the images, each with its own lines
        kspace = measured.movedim(0, -1) / scale
        served = {
            "input": kspace,
            "measured_kspace": kspace,
            "target": wanted.kspace.movedim(0, -1) / scale,
            "mask": mask.movedim(0, -1)[None],
            "sensitivity_complex": _series(coils, images),
            "lesion_mask": _series(lesion, images),
        }
    else:
        served = {
            "input": observed / scale,
            "target": target,
            "contrast_kspace": measured / scale,
            "contrast_mask": mask,
            "sensitivity_complex": coils,
            "lesion_mask": lesion,
        }
    return {
        **served,
        **found,
        "saturation_weight": wanted.weight,
        "offsets_ppm": scan.offsets_ppm,
        "saturation_b1_ut": scale.new_tensor(scan.b1_ut),
        "map_mask": inside.float(),
        "b0_hz": pooled(maps, b0),
        "b_values": scale.new_zeros(()),
        "scale": scale,
        **scan_vectors(config, play, maps, std, scale),
        **varied_facts(row, scan, device),
    }
