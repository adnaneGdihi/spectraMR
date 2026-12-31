"""The parameters a mapping network is trained and scored on: their batch keys, units and errors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch

from spectramr.core.map_units import MAP_FLOOR, MAP_UNITS
from spectramr.core.metrics.lesion_visibility import unseen
from spectramr.data.batch_types import read_batch_field
from spectramr.models.losses.elementary import shared_loss

__all__ = [
    "MAP_UNITS",
    "averages_of",
    "item_weights",
    "lesion_weights",
    "log_error",
    "log_maps",
    "log_of",
    "lookup",
    "map_mask",
    "protocols_of",
    "require",
    "segmentation_loss",
    "table_field",
]

#: A perfusion-weighted difference is zero in much of the head; below this share of the unit it
#: counts as zero.
_FLOORS = {"perfusion": 0.1}


def lookup(fields: Any, name: str) -> torch.Tensor | None:
    """``name`` or its unit spelling ``<name>_ms``; the lesion mask is a ``segmentation`` target."""
    names = (name, f"{name}_ms") if name != "segmentation" else (name, "lesion_mask")
    if isinstance(fields, Mapping):
        return next((fields[n] for n in names if fields.get(n) is not None), None)
    return read_batch_field(fields, *names)


def require(fields: Any, name: str) -> torch.Tensor:
    """:func:`lookup` of a field the caller has already established is there."""
    if (value := lookup(fields, name)) is None:
        raise ValueError(f"the batch has no {name!r}")
    return value


def map_mask(batch: Any, like: torch.Tensor) -> torch.Tensor:
    """Where the maps mean something: the batch's ``map_mask``, else everywhere."""
    mask = read_batch_field(batch, "map_mask")
    return torch.ones_like(like) if mask is None else mask.to(like.device, like.dtype)


def item_weights(batch: Any, weights: torch.Tensor, *names: str) -> torch.Tensor:
    """``weights`` ``[B, ...]``, 0 for the items whose ``has_<name>`` flag (the first of ``names``
    the batch has) is false; unchanged in a batch without one."""
    has = read_batch_field(batch, *(f"has_{name}" for name in names))
    if has is None:
        return weights
    has = has.to(weights.device, weights.dtype).reshape(-1, *[1] * (weights.dim() - 1))
    return weights * has


def table_field(
    table: Any, index: int, key: str, batch: int, device: torch.device, default: float = 0.0
) -> torch.Tensor:
    """``[B]`` on ``device``: ``key`` of contrast ``index``'s row, ``default`` for a row without
    it. The collate leaves the table's columns on the device or the host."""
    value = torch.as_tensor(table[index].get(key, default), dtype=torch.float32)
    return value.to(device, non_blocking=True).reshape(-1).expand(batch)


def protocols_of(table: Any) -> list[tuple[float, float, float]]:
    """``(TR, TE, b)`` per contrast from the collated acquisition table, one session per batch."""
    rows = [
        [torch.as_tensor(row[key]).reshape(-1) for key in ("TR_ms", "TE_ms", "b_s_per_mm2")]
        for row in table
    ]
    if any(bool((value != value[0]).any()) for row in rows for value in row):
        raise ValueError("the samples of one batch must share their protocols")
    found = [tuple(float(value[0]) for value in row) for row in rows]
    return cast("list[tuple[float, float, float]]", found)


def averages_of(table: Any) -> list[int]:
    """The signal averages of each contrast; a table that names none was scanned once."""
    return [int(torch.as_tensor(row.get("averages", 1)).reshape(-1)[0]) for row in table]


def lesion_weights(batch: Any, mask: torch.Tensor, boost: float) -> torch.Tensor:
    """``mask`` with lesion voxels counted ``1 + boost`` times."""
    if boost == 0.0:
        return mask
    lesion = read_batch_field(batch, "lesion_mask")
    if lesion is None:
        raise ValueError("training.multi_parameter.lesion_boost needs a batch with lesion_mask")
    lesion = item_weights(batch, lesion.to(mask.device, mask.dtype), "lesion_mask")
    return mask * (1.0 + boost * lesion)


def log_of(value: torch.Tensor, name: str) -> torch.Tensor:
    return (value / MAP_UNITS[name]).clamp_min(_FLOORS.get(name, MAP_FLOOR)).log()


def log_error(
    prediction: torch.Tensor, target: torch.Tensor, name: str, mask: torch.Tensor
) -> torch.Tensor:
    """Mean ``|log(prediction / target)|`` inside ``mask``: a relative error, so CSF, whose T2 is
    thirty times that of white matter, does not outweigh the rest."""
    error = (log_of(prediction, name) - log_of(target, name)).abs()
    return shared_loss("weighted_residual_mean")(error, mask)


def log_maps(fields: Any, names: list[str], mask: torch.Tensor) -> torch.Tensor:
    """``[B, len(names), H, W]`` log maps, 0 outside ``mask``."""
    found = [require(fields, name) for name in names]
    return torch.cat([log_of(m, n) * mask for m, n in zip(found, names, strict=True)], dim=1)


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    cnr: torch.Tensor | None = None,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary cross-entropy plus one minus the soft Dice of the batch.

    ``cnr`` ``[B, N_c]`` leaves out the voxels of a lesion that no contrast of its session shows:
    asking for one would teach the network to guess. ``keep`` leaves out voxels by weight 0.
    """
    if logits.shape != target.shape:
        raise ValueError(f"segmentation {tuple(logits.shape)} against {tuple(target.shape)}")
    p = torch.sigmoid(logits)
    keep = torch.ones_like(target) if keep is None else keep
    if cnr is not None:
        keep = keep * (1.0 - unseen(cnr).to(target.dtype)[:, None, None, None] * (target > 0))
    dice = (2 * (p * target * keep).sum() + 1.0) / (((p + target) * keep).sum() + 1.0)
    bce = shared_loss("bce_with_logits", reduction="none")(logits, target)
    return (bce * keep).sum() / keep.sum().clamp_min(1.0) + 1.0 - dice
