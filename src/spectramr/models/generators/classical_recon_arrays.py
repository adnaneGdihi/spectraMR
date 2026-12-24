"""Who owns each array a ``spectramr_io`` solver reads: a config block or a batch key.

An array with no owner here is refused; so is a coupled axis no loader delivers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import torch

from spectramr.data.index.quantitative_records import INPUT_MAP_KEYS
from spectramr.data.index.scan_records import inline_defaults
from spectramr.infrastructure.physics.signal_models.flow_encoding import encoding_directions
from spectramr.models.generators.classical_recon_scan import scan_values

__all__ = [
    "ARRAY_OWNERS",
    "DELIVERED_AXES",
    "KSPACE_SERIES",
    "ArrayOwner",
    "AxisOwner",
    "arrays_to_collect",
    "mixed_units",
    "solver_arrays",
    "target_map_stack",
]


class AxisOwner(NamedTuple):
    """The loader route that serves a coupled axis as its own dim, to methods of ``domain``."""

    domain: str
    key: str
    declared: Callable[[Any], bool]


def _contrast_series(data: Any) -> bool:
    # The quantitative loader stacks one input path per echo, b-value or flip angle on the
    # channel axis.
    block = data.quantitative
    return data.dataset_type == "quantitative" and block.enabled and block.input_source != "maps"


_CONTRAST_SERIES = AxisOwner(
    "image",
    "data.dataset_type: quantitative (quantitative.enabled, input_source: contrasts)",
    _contrast_series,
)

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
    "frame": _KSPACE_SERIES,
    "slice": _VOLUME,
    "velocity_encoding": _KSPACE_SERIES,
}


class ArrayOwner(NamedTuple):
    """``unit`` is what the owner declares; ``key`` is what to set. ``trial(data)`` is a value for
    the audit's solve of one item of 4 x 4 voxels, ``None`` where only the records know it."""

    unit: str
    key: str
    declared: Callable[[Any], bool]
    value: Callable[[Any, Mapping[str, Any]], torch.Tensor]
    trial: Callable[[Any], torch.Tensor] | None = None


def _scan_values(field: str, unit: str = "ms") -> ArrayOwner:
    def declared(data: Any) -> bool:
        return field in inline_defaults(data.acquisition_metadata)

    def value(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
        return torch.tensor(scan_values(data)[field], dtype=torch.float32)

    key = f"data.acquisition_metadata (enabled, source: yaml_inline, defaults.{field})"
    return ArrayOwner(unit, key, declared, value, lambda data: value(data, {}))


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
        lambda data: torch.ones(1, 4, 4),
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
    if values.ndim == 2:
        # One row has nothing to differ from: no host read.
        if len(values) > 1 and not bool((values == values[0]).all()):
            raise ValueError("classical_recon: the samples of a batch must share their b-values.")
        values = values[0]
    return values.to(torch.float32)


def _magnitude(data: Any, batch: Mapping[str, Any]) -> torch.Tensor:
    value = batch.get("magnitude")
    if value is None:
        raise ValueError(
            "classical_recon: the batch holds no 'magnitude'; each record of the chi manifest "
            "states magnitude_path."
        )
    return value


ARRAY_OWNERS: dict[str, ArrayOwner] = {
    "magnitude": ArrayOwner("as_magnitude", _VOLUME.key, _VOLUME.declared, _magnitude),
    "te": _scan_values("TE"),
    "ti": _scan_values("TI"),
    "flip_angle": _scan_values("FA", "deg"),
    "b1": _input_map("b1", "ratio"),
    "t1": _input_map("t1", "ms"),
    "b_values": ArrayOwner(
        "s/mm^2",
        "data.acquisition_metadata (enabled, fields: [b_value])",
        lambda data: (
            data.acquisition_metadata.enabled and "b_value" in data.acquisition_metadata.fields
        ),
        _b_values,
    ),
    "venc": ArrayOwner(
        "as_venc",
        "data.phase_contrast (enabled, venc)",
        lambda data: data.phase_contrast.enabled,
        _venc,
        lambda data: _venc(data, {}),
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
    names = [str(n) for n in data.quantitative.target_maps]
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
    stack = torch.stack([outputs[n] for n in names], dim=1)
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
