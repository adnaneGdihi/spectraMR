"""The saturation scans of ``spectramr_io``, and ``data.scanner_twin.saturation`` in their terms. SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.core.saturation_vary import choice_of, spread_of

__all__ = ["GROWTH", "Growth", "library", "pools_of", "scan_of"]

#: The entry of ``TissueMaps.record`` that holds the :class:`Growth` of a grown tumour.
GROWTH = "growth"
#: The compartments of ``tumour_growth.DENSITY_KNOTS`` after the host.
_COMPARTMENTS = ("oedema", "tumour_rim", "tumour_core")


class Growth(NamedTuple):
    """How far a tumour has replaced its host. ``with_tumour`` blends T1, T2 and PD by the density,
    while the labels step at its knots."""

    density: torch.Tensor
    #: The labels of the same patient without the tumour.
    host: torch.Tensor


_NEEDS = {
    "saturation_scan": (
        "Readout",
        "SaturationTrain",
        "acquire_cest",
        "acquire_mt",
        "check_saturation",
    ),
    "tissue_pools": ("tissue_pools",),
}


def library(name: str) -> Any:
    """``saturation_scan`` or ``tissue_pools`` of the installed ``spectramr_io``."""
    user = "data.scanner_twin.item: saturation needs a spectramr_io with saturation scans"
    return extension_submodule(user, name, _NEEDS[name])


def pools_of(maps: Any, row: Any) -> Any:
    """The exchanging pools of ``maps`` that ``data.scanner_twin.saturation`` asks for: by label, and
    in a grown tumour by the density that blends its T1."""
    pools, growth = _by_label(maps, row), maps.record.get(GROWTH)
    if growth is None:
        return pools
    names = (*maps.label_names, *(n for n in _COMPARTMENTS if n not in maps.label_names))
    whole = [torch.full_like(maps.labels, names.index(name)) for name in _COMPARTMENTS]
    levels = torch.stack(
        [
            _by_label(replace(maps, labels=labels, label_names=names), row).values
            for labels in (growth.host, *whole)
        ]
    )
    blended = _between(levels, growth.density.clamp(0, 1))
    return replace(pools, values=torch.where(growth.density > 0, blended, pools.values))


def _between(levels: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
    """``levels`` ``[knot, quantity, y, x]`` at ``density`` ``[y, x]``: in log space, as the blend of
    T1, and in linear space where an end is not positive (a position in ppm, an empty pool)."""
    growth = extension_submodule("a grown tumour", "tumour_growth", ("DENSITY_KNOTS",))
    knots = density.new_tensor(growth.DENSITY_KNOTS)
    i = torch.bucketize(density, knots[1:-1])
    t = ((density - knots[i]) / (knots[i + 1] - knots[i])).clamp(0, 1)
    at = i.expand(1, levels.shape[1], *i.shape)
    low, high = levels.gather(0, at)[0], levels.gather(0, at + 1)[0]
    positive = (low > 0) & (high > 0)
    a, b = (torch.where(positive, end, 1.0).log() for end in (low, high))
    return torch.where(positive, torch.exp(a + t * (b - a)), low + t * (high - low))


def _by_label(maps: Any, row: Any) -> Any:
    return library("tissue_pools").tissue_pools(
        maps, solutes=row.solutes, values=row.values, lineshape=row.lineshape,
        extrapolate=row.extrapolate, **choice_of(row), **spread_of(row),
    )  # fmt: skip


def scan_of(scans: Any, row: Any) -> dict[str, Any]:
    """The train and the offsets of ``data.scanner_twin.saturation`` as the library names them."""
    t, scan = row.train, row.scan
    train = scans.SaturationTrain(
        b1_ut=t.b1_ut, pulse_ms=t.pulse_ms, pulses=t.pulses, gap_ms=t.gap_ms, shape=t.shape,
        delay_ms=t.delay_ms,
    )  # fmt: skip
    if scan.kind == "magnetisation_transfer":
        return {"train": train, "offset_hz": scan.offset_hz}
    return {"train": train, "offsets_ppm": scan.offsets_ppm}
