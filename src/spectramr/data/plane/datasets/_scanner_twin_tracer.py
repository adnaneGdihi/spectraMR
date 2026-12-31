"""The ``tracer`` item: images of one slice while a contrast bolus passes, or at several delays after
blood was labelled, and the images or the map a network learns from them. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_tracer import TRACER_MAPS, image_times_s
from spectramr.core.tracer_series import tracer_series
from spectramr.data.plane.datasets._scanner_twin_carried import total_b0
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased
from spectramr.data.plane.datasets._scanner_twin_image_series import ImagesScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_reception import served_target
from spectramr.data.plane.datasets._scanner_twin_targets import pooled
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["TracerScanner", "tracer_facts", "tracer_item"]


class TracerScanner(ImagesScanner):
    def images(self) -> int:
        return self.config.tracer.agent.images


def tracer_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if (row := config.tracer) is None:
        return {}
    return {
        "tracer": {
            **stated(row),
            "values": "ASSUMPTIONS of spectramr_io.first_pass and perfusion_kinetics unless given",
            "images": "each in the steady state of the tissue at its middle",
            "map_units": {k: v.unit for k, v in TRACER_MAPS.items() if row.agent.kind in v.kinds},
        }
    }


@register_item_kind("tracer", scanner=TracerScanner)
def tracer_item(
    scanner: TracerScanner, *, protocol: str, patient_class: str, preset: str,
    patient_seed: int, item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` ``[T, H, W]``, the images on one scale; ``target`` the same noise-free and fully sampled, or
    one map ``[1, H, W]`` over its full scale. ``docs/scanner_twin.rst`` lists every key."""
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    row, play, n = config.tracer, config.protocols[protocol], config.matrix
    # The R2* of the agent goes on top of that of the tissue, so the tissue has its own first.
    maps = dephased(config, scanner.render(patient_class, patient_seed, volunteer, preset))
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(gen, maps, preset, anatomy, coil_seed)
    series = tracer_series(maps, row.agent, image_times_s(config, play))
    kept: list[list[int]] = [[] for _ in series.objects]
    for line in lines:
        kept[line // n].append(line % n)
    scans = [
        scanner.acquire(
            anatomy, protocol, one, condition, kept[t], derived_seed(noise_seed, f"tracer.{t}")
        )
        for t, one in enumerate(series.objects)
    ]  # fmt: skip
    observed = torch.cat([s.combine(s.measured) for s in scans])
    scale = HEADROOM * observed.amax()
    inside = pooled(maps, (maps.pd > 0).float()) >= 0.5
    truths = {k: pooled(maps, v.to(maps.pd)) * inside for k, v in series.truths.items()}
    if row.target == "series":
        coils = config.scanners[preset].coils
        full = [s.combine(served_target(config, play, coils, s, noise_seed)) for s in scans]
        target = torch.cat(full) / scale
    else:
        target = truths[row.target] / TRACER_MAPS[row.target].full_scale
    field = torch.as_tensor(total_b0(condition), dtype=torch.float32, device=scale.device)
    return {
        **truths,
        **{k: scale.new_tensor(v) for k, v in series.courses.items()},
        "input": observed / scale,
        "target": target,
        "contrast_kspace": torch.stack([s.measured for s in scans]) / scale,
        "contrast_mask": torch.cat([s.mask for s in scans]),
        "sensitivity_complex": scans[0].coils,
        "map_mask": inside.float(),
        "b0_hz": pooled(maps, field.expand(maps.pd.shape)),
        "lesion_mask": pooled(maps, maps.lesion),
        "b_values": scale.new_zeros(()),
        "scale": scale,
    }
