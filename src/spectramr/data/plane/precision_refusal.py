"""The plane's float64 refusal: its Rust gamma and z-score stages return float32 for float64 input."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.data.plane_spec.build import _MEMBERS
from spectramr.data.plane_spec.errors import PlaneRefused

__all__ = ["F64_UNSERVED", "refuse_double_precision_stages"]

#: Stage kind -> the YAML setting that mounts it.
F64_UNSERVED = {
    "RandomGamma": "data.augmentation.enable_gamma",
    "Gamma": "data.augmentation.enable_gamma",
    "ZNormalization": "data.processing.normalization_type: standard",
}
_REASON = (
    "the plane has no float64 path for {kind} (spectramr_io#182) and returns float32 under "
    "data.precision.mode: double; set data.precision.mode: single, or disable {setting}"
)


def _kinds(transform: Any) -> Any:
    yield type(transform).__name__
    for member in _MEMBERS.get(type(transform).__name__, lambda _t: ())(transform):
        yield from _kinds(member)


def refuse_double_precision_stages(precision_mode: str, chain_steps: Mapping[str, Any]) -> None:
    """Raise ``PlaneRefused`` when ``data.precision.mode`` is ``double`` and a walked chain mounts
    a stage in ``F64_UNSERVED``; the walked chain decides, so a skipped or disabled stage passes."""
    if precision_mode != "double":
        return
    for steps in chain_steps.values():
        for step in steps:
            for transform in step.transforms:
                for kind in _kinds(transform):
                    if kind in F64_UNSERVED:
                        reason = _REASON.format(kind=kind, setting=F64_UNSERVED[kind])
                        raise PlaneRefused("stage", kind, "data.precision.mode", reason)
