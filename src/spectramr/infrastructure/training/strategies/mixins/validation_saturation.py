"""The simulated truth of a CEST or magnetisation transfer series, from the validation batch to the
metrics that grade the saturation effect."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.saturation_regions import SERIES_FIELDS
from spectramr.data.batch_fields import batch_tensor
from spectramr.infrastructure.physics.fft_ops import sense_adjoint
from spectramr.infrastructure.training.whole_items import IMAGE_INDEX

__all__ = ["saturation_fields"]

_READ = ("offsets_ppm", "saturation_b1_ut", "bound_fraction", "lesion_mask")


def saturation_fields(
    names: tuple[str, ...], batch_data: Any, target: torch.Tensor, maps: torch.Tensor | None
) -> dict[str, torch.Tensor]:
    """The ``series_*`` fields ``names`` need, a row for each row of ``target``: an item of
    ``[B, I, H, W]`` magnitudes, or an image of ``[B I, 2 C, H, W]`` coil k-space
    (``whole_items.images_as_rows``). Empty when no metric needs them."""
    wanted = [n for n in names if set(SERIES_FIELDS) & set(MetricsRegistry.needs(n))]
    if not wanted:
        return {}
    found = {key: batch_tensor(batch_data, key) for key in _READ}
    if missing := sorted(k for k, v in found.items() if v is None):
        raise ValueError(
            f"{wanted} grade the saturation effect of a simulated series, and the validation batch has "
            f"no {missing}: use data.dataset_type: scanner_twin with item: saturation."
        )
    offsets, b1, bound, lesion = (
        v.to(target.device, non_blocking=True) for v in found.values() if v is not None
    )
    images = offsets.shape[1]
    as_rows = batch_tensor(batch_data, IMAGE_INDEX) is not None
    # Coil maps without the row index: one image of each scan, whose coils would pass for images.
    is_item = target.shape[1] == images and maps is None
    if target.shape[0] != offsets.shape[0] or not (as_rows or is_item):
        raise ValueError(
            f"{wanted} read the {images} images of a scan together, and the validation batch holds "
            f"{offsets.shape[0]} scans with a target {tuple(target.shape)}: keep the scans whole"
        )
    if as_rows:
        if maps is None:
            raise ValueError(
                f"{wanted} combine the coils of the target; the batch has no coil maps"
            )
        target = sense_adjoint(as_complex_coils(target, name="target"), maps).abs()
        target = target.reshape(-1, 1, *target.shape[-2:])
    tissue, inside = bound > 0, lesion >= 0.5
    regions = torch.cat([tissue & ~inside, tissue & inside], 1).float()
    return {
        "series_target": target,
        "series_regions": regions,
        "series_offsets_ppm": offsets,
        "series_b1_ut": b1,
    }
