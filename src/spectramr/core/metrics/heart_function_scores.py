"""How far the pumping read off predicted class maps of a simulated heart is from its true value, in
percentage points. The maps are those of ``data.scanner_twin.item: cine`` with ``target: labels`` and
``serve: ed_es``: every slice at end-diastole, then every slice at end-systole."""

from __future__ import annotations

import torch

from spectramr.core.heart_twin import CAVITY

__all__ = ["HEART_SCORES", "heart_scores"]

#: The validation key of each score; ``floor`` is what the true class maps themselves give.
HEART_SCORES = (
    "val_ejection_fraction_error",
    "val_ejection_fraction_floor",
    "val_fractional_area_change_error",
    "val_fractional_area_change_floor",
)


def _ejected(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B]`` share of the cavity's volume, and of its area in the middle slice, that the beat of
    ``labels`` ``[B, 2 * slices, H, W]`` ejects. In [0, 1]; without a cavity at end-diastole: 0."""
    inside = (labels == CAVITY[0]) | (labels == CAVITY[1])
    area = inside.flatten(2).sum(2).double().unflatten(1, (2, -1))
    middle = area[..., area.shape[-1] // 2]

    def share(volume: torch.Tensor) -> torch.Tensor:
        rest, peak = volume.unbind(1)
        return ((rest - peak) / rest.clamp_min(1.0)).clamp(0.0, 1.0)

    return share(area.sum(-1)), share(middle)


def heart_scores(
    predicted: torch.Tensor, truth: torch.Tensor, *, ejection_fraction: torch.Tensor,
    fractional_area_change: torch.Tensor,
) -> dict[str, torch.Tensor]:  # fmt: skip
    """:data:`HEART_SCORES` of class maps ``[B, 2 * slices, H, W]``, the mean over the batch. The
    ejection fraction needs a stack over the whole ventricle, so one slice gives none."""
    names = {
        "ejection_fraction": ejection_fraction,
        "fractional_area_change": fractional_area_change,
    }
    out = {}
    for kind, maps in (("error", predicted), ("floor", truth)):
        for (name, stated), found in zip(names.items(), _ejected(maps), strict=True):
            if name == "ejection_fraction" and predicted.shape[1] == 2:
                continue
            off = (found - stated.to(found).reshape(-1)).abs().mean()
            out[f"val_{name}_{kind}"] = 100.0 * off
    return out
