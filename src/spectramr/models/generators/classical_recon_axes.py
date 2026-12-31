"""Which loader route serves a series axis that a ``spectramr_io`` solver couples.

An axis no route here serves is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

__all__ = ["DELIVERED_AXES", "KSPACE_SERIES", "AxisOwner", "axis_owner", "serves_images"]


class AxisOwner(NamedTuple):
    """The loader route that serves a coupled axis as its own dim, to methods of ``domain``."""

    domain: str
    key: str
    declared: Callable[[Any], bool]


def _contrast_series(data: Any) -> bool:
    # The quantitative loader stacks one input path per echo, b-value, flip angle, delay,
    # saturation state or offset on the channel axis.
    block = data.quantitative
    return data.dataset_type == "quantitative" and block.enabled and block.input_source != "maps"


_CONTRAST_SERIES = AxisOwner(
    "image",
    "data.dataset_type: quantitative (quantitative.enabled, input_source: contrasts)",
    _contrast_series,
)

#: Complex images have the coils of one combined image.
_COMPLEX_SERIES = AxisOwner(
    "coil_images",
    "data.dataset_type: quantitative (quantitative.enabled, input_source: contrasts, input_holds: "
    "complex, phase_paths in every record)",
    lambda data: _contrast_series(data) and data.quantitative.input_holds == "complex",
)
#: The axes a method of coil images can read from them.
_COMPLEX_AXES = frozenset({"echo", "offset", "temporal"})

#: The one loader of undersampled k-space series, with exact images to score against.
KSPACE_SERIES = "flow_synthetic"

_KSPACE_SERIES = AxisOwner(
    "kspace",
    f"data.dataset_type: {KSPACE_SERIES} (flow_synthetic.enabled)",
    lambda data: data.dataset_type == KSPACE_SERIES and data.flow_synthetic.enabled,
)

#: The one map route whose loader serves the region mask such a method needs.
_VOLUME = AxisOwner(
    "image",
    "data.dataset_type: quantitative (quantitative.enabled, target_maps: [chi])",
    lambda data: _contrast_series(data) and "chi" in data.quantitative.target_maps,
)

DELIVERED_AXES: dict[str, AxisOwner] = {
    "echo": _CONTRAST_SERIES,
    "diffusion_encoding": _CONTRAST_SERIES,
    "flip_angle": _CONTRAST_SERIES,
    "delay": _CONTRAST_SERIES,
    "saturation": _CONTRAST_SERIES,
    "offset": _CONTRAST_SERIES,
    "frame": _KSPACE_SERIES,
    "slice": _VOLUME,
    "velocity_encoding": _KSPACE_SERIES,
}


def axis_owner(axis: str, domain: str) -> AxisOwner | None:
    """The route that serves ``axis`` to a method that reads ``domain``, if any does."""
    if domain == "coil_images":
        return _COMPLEX_SERIES if axis in _COMPLEX_AXES else None
    route = DELIVERED_AXES.get(axis)
    return route if route is not None and route.domain == domain else None


def serves_images(meta: Mapping[str, Any], data: Any) -> bool:
    """The method reads images, and as the arm's image loader serves them."""
    domain = meta["input_domain"]
    return domain == "image" or (domain == "coil_images" and _COMPLEX_SERIES.declared(data))
