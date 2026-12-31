"""Who owns each array a ``spectramr_io`` solver reads: a config block or a batch key.

An array with no owner here is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import torch

from spectramr.data.index.quantitative_records import INPUT_MAP_KEYS
from spectramr.data.index.scan_records import RECORD_SERIES, inline_defaults
from spectramr.infrastructure.physics.signal_models.flow_encoding import encoding_directions
from spectramr.models.generators.classical_recon_axes import DELIVERED_AXES
from spectramr.models.generators.classical_recon_scan import scan_values
from spectramr.models.generators.classical_recon_thermometry import DRIFT_REFERENCE

__all__ = [
    "ARRAY_OWNERS",
    "SERIES_MAPS",
    "ArrayOwner",
    "arrays_to_collect",
    "map_channels",
    "mixed_units",
    "solver_arrays",
    "stack_maps",
    "target_map_stack",
]

#: Maps with one plane per image of the series: such a map fills as many channels.
SERIES_MAPS = frozenset({"temperature"})


def map_channels(maps: Sequence[str], images: int) -> int:
    """The channels ``maps`` fill for a series of ``images``."""
    return sum(images if name in SERIES_MAPS else 1 for name in maps)


class ArrayOwner(NamedTuple):
    """``unit`` is what the owner declares; ``key`` is what to set. ``trial`` is a value for
    the audit's solve of one item of 4 x 4 voxels, from the values one record states; it, or its
    value, is ``None`` where neither says it."""

    unit: str
    key: str
    declared: Callable[[Any], bool]
    value: Callable[[Any, Mapping[str, Any]], torch.Tensor]
    trial: Callable[[Any, Mapping[str, Any]], torch.Tensor | None] | None = None


def _scan_values(field: str, unit: str = "ms") -> ArrayOwner:
    def declared(data: Any) -> bool:
        return field in inline_defaults(data.acquisition_metadata)

    def value(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
        return torch.tensor(scan_values(data)[field], dtype=torch.float32)

    key = f"data.acquisition_metadata (enabled, source: yaml_inline, defaults.{field})"
    return ArrayOwner(unit, key, declared, value, value)


def _series_values(record_key: str, unit: str, scale: float = 1.0) -> ArrayOwner:
    """One value per image, stated in the config or by each record; ``scale`` gives ``unit``."""
    batch_key, field, _ = RECORD_SERIES[record_key]

    def known(data: Any, batch: Mapping[str, Any]) -> torch.Tensor | None:
        if (own := batch.get(batch_key)) is not None:
            return scale * _shared(own, record_key).to(torch.float32)
        values = scan_values(data).get(field)
        return None if values is None else scale * torch.tensor(values, dtype=torch.float32)

    def value(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
        if (values := known(data, batch)) is None:
            raise ValueError(
                f"classical_recon: the batch holds no {batch_key!r}: each record states "
                f"{record_key}, or data.acquisition_metadata.defaults.{field} does for all."
            )
        return values

    def declared(data: Any) -> bool:
        block = data.acquisition_metadata
        return field in inline_defaults(block) or (block.enabled and field in block.fields)

    key = (
        f"data.acquisition_metadata (enabled, source: yaml_inline, defaults.{field}; or fields: "
        f"[{field}] and {record_key} in every record)"
    )
    return ArrayOwner(unit, key, declared, value, known)


def _shared(values: torch.Tensor, name: str) -> torch.Tensor:
    """The one row of a batch's ``values``, which its samples must share."""
    if values.ndim < 2:
        return values
    # One row has nothing to differ from: no host read.
    if len(values) > 1 and not bool((values == values[0]).all()):
        raise ValueError(f"classical_recon: the samples of a batch must share their {name}.")
    return values[0]


def _input_map(name: str, unit: str) -> ArrayOwner:
    """A measured map of the record, one value per voxel of its images."""
    batch_key = INPUT_MAP_KEYS[name]

    def value(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
        values = batch.get(batch_key)
        if values is None or values.ndim != 4 or values.shape[1] != 1:
            shape = None if values is None else tuple(values.shape)
            raise ValueError(
                f"classical_recon: the batch's {batch_key!r} must be [B, 1, H, W], got {shape}."
            )
        return values[:, 0].to(torch.float32)

    return ArrayOwner(
        unit,
        f"data.quantitative.input_maps: [{name}]",
        lambda data: name in data.quantitative.input_maps,
        value,
        lambda data, batch: torch.ones(1, 4, 4),
    )


def _venc(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
    """One encoding velocity per direction, in m/s; the velocities come out in it."""
    block = data.phase_contrast
    return torch.full((encoding_directions(block.encoding_scheme),), block.venc)


def _b_values(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
    values = batch.get("b_values")
    if values is None:
        raise ValueError(
            "classical_recon: the batch holds no 'b_values' (.bval sidecars, or the "
            "quantitative manifest's per-record b_values)."
        )
    return _shared(values, "b-values").to(torch.float32)


def _magnitude(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
    value = batch.get("magnitude")
    if value is None:
        raise ValueError(
            "classical_recon: the batch holds no 'magnitude'; each record of the chi manifest "
            "states magnitude_path."
        )
    return value


_SLICES = DELIVERED_AXES["slice"]

ARRAY_OWNERS: dict[str, ArrayOwner] = {
    "magnitude": ArrayOwner("as_magnitude", _SLICES.key, _SLICES.declared, _magnitude),
    "te": _scan_values("TE"),
    "ti": _scan_values("TI"),
    "flip_angle": _scan_values("FA", "deg"),
    "tr": _scan_values("TR"),
    "delay": _series_values("post_label_delay_ms", "s", 1e-3),
    "label": _series_values("asl_label", "ratio"),
    "offsets": _series_values("saturation_offset_ppm", "ppm"),
    "b1": _input_map("b1", "ratio"),
    "t1": _input_map("t1", "ms"),
    "m0": _input_map("m0", ""),
    "shift": _input_map("shift", "ppm"),
    DRIFT_REFERENCE: _input_map(DRIFT_REFERENCE, ""),
    "b_values": ArrayOwner(
        "s/mm^2",
        "data.acquisition_metadata (enabled, fields: [b_value])",
        lambda data: (
            data.acquisition_metadata.enabled and "b_value" in data.acquisition_metadata.fields
        ),
        _b_values,
        lambda data, batch: _b_values(data, batch) if "b_values" in batch else None,
    ),
    "venc": ArrayOwner(
        "as_venc",
        "data.phase_contrast (enabled, venc)",
        lambda data: data.phase_contrast.enabled,
        _venc,
        _venc,
    ),
}


def arrays_to_collect(required: Sequence[str], data: Any) -> tuple[str, ...]:
    """What a strategy collects: the method's ``required`` arrays and every declared input map."""
    return (*required, *(n for n in data.quantitative.input_maps if n not in required))


def mixed_units(meta: Mapping[str, Any], maps: Sequence[str]) -> str | None:
    """Why ``maps`` cannot share one score, else ``None``: an error in ms and one in 1/ms have
    no mean."""
    units = {str(name): unit for name, _, unit in meta["outputs"] if name in maps}
    if len(set(units.values())) < 2:
        return None
    return f"data.quantitative.target_maps mixes units {units}: score maps of one unit per arm."


def target_map_stack(
    outputs: Mapping[str, torch.Tensor], data: Any, meta: Mapping[str, Any]
) -> torch.Tensor:
    """``[B, M, ...]``: a fit's outputs named by ``data.quantitative.target_maps``, the order of
    the loader's ``target``. NaN where the method's ``valid`` is 0."""
    return stack_maps(outputs, [str(n) for n in data.quantitative.target_maps], meta)


def stack_maps(
    outputs: Mapping[str, torch.Tensor], names: Sequence[str], meta: Mapping[str, Any]
) -> torch.Tensor:
    """``[B, M, ...]`` of the outputs called ``names``, NaN where the method failed; one of
    ``SERIES_MAPS`` fills a channel per image."""
    if not names:
        raise ValueError(
            "classical_recon: data.quantitative.target_maps is empty; name the maps to score "
            f"among {sorted(outputs)}."
        )
    if missing := sorted(set(names) - set(outputs)):
        raise ValueError(
            f"classical_recon: data.quantitative.target_maps asks for {missing}; the method "
            f"returns {sorted(outputs)}."
        )
    if reason := mixed_units(meta, names):
        raise ValueError(f"classical_recon: {reason}")
    planes = [outputs[n] if n in SERIES_MAPS else outputs[n].unsqueeze(1) for n in names]
    stack = torch.cat(planes, dim=1)
    valid = outputs.get("valid")
    return stack if valid is None else stack.masked_fill(valid.unsqueeze(1) == 0, float("nan"))


def solver_arrays(
    names: Sequence[str], data: Any, batch: Mapping[str, Any], device: torch.device
) -> dict[str, torch.Tensor]:
    """The named arrays on ``device``; raises when an owner does not declare one."""
    out = {}
    for name in names:
        owner = ARRAY_OWNERS[name]
        if not owner.declared(data):
            raise ValueError(f"classical_recon: the method needs {name!r}: set {owner.key}.")
        out[name] = owner.value(data, batch).to(device)
    return out
