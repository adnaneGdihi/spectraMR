"""Methods that solve all slices of a volume together: their layout, and the constant a map lacks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

__all__ = [
    "GEOMETRY_PARAMETERS",
    "MEAN_FREE_MAPS",
    "geometry_parameters",
    "mask_bounds_score",
    "mask_is_region",
    "phase_scale",
    "returns_susceptibility",
    "scored_map_record",
    "solve_volume",
    "solves_volume",
    "volume_options",
    "with_field_geometry",
    "without_region_mean",
]

#: Maps known only up to a constant: a field map does not determine the mean susceptibility.
MEAN_FREE_MAPS = frozenset({"chi"})


def solves_volume(meta: Mapping[str, Any]) -> bool:
    """The method couples the slices, so it takes volumes and not slices."""
    return list(meta["coupled"]) == ["slice"]


def mask_is_region(meta: Mapping[str, Any]) -> bool:
    """A field method's mask is an object region; any other method's is the sampling mask."""
    return meta["family"] == "field"


def mask_bounds_score(meta: Mapping[str, Any]) -> bool:
    """Only the voxels of the mask are scored. A method that returns a ``background`` fits it on the
    mask's voxels and answers for all: scoring the mask alone would leave out what it is for."""
    return mask_is_region(meta) and "background" not in {o[0] for o in meta["outputs"]}


def phase_scale(meta: Mapping[str, Any], value: float | None) -> float | None:
    """Radians of phase per ppm of field, stated exactly for a method that returns radians. A fit
    voxel by voxel reads complex images and no field map: its phase output is only reported."""
    name, fits = meta["name"], meta.get("family") == "pixelwise_fit"
    phase = not fits and any(unit == "rad" for _, _, unit in meta["outputs"])
    if phase and value is None:
        raise ValueError(
            f"classical_recon: {name!r} reads phase in radians and the field map is in ppm: state "
            "model.model_kwargs.phase_rad_per_ppm (2 pi gamma B0 TE, gamma in MHz/T, TE in s)."
        )
    if not phase and value is not None:
        raise ValueError(f"classical_recon: {name!r} does not read phase_rad_per_ppm.")
    if value is not None and not value > 0:
        raise ValueError(f"classical_recon: phase_rad_per_ppm must be positive, got {value}.")
    return value


def volume_options(
    meta: Mapping[str, Any], phase_rad_per_ppm: float | None, magnitude_weights: bool
) -> tuple[float | None, tuple[str, ...]]:
    """The phase scale and the arrays a volume method is told to read beside its field."""
    if not isinstance(magnitude_weights, bool):
        raise ValueError(
            f"classical_recon: magnitude_weights is true or false, got {magnitude_weights!r}."
        )
    if magnitude_weights and not (solves_volume(meta) and "weights" in meta["optional"]):
        raise ValueError(f"classical_recon: {meta['name']!r} does not read magnitude_weights.")
    return phase_scale(meta, phase_rad_per_ppm), ("magnitude",) if magnitude_weights else ()


def returns_susceptibility(meta: Mapping[str, Any]) -> bool:
    """The method returns a map known only up to a constant."""
    return bool(MEAN_FREE_MAPS & {o[0] for o in meta["outputs"]})


def with_field_geometry(
    meta: Mapping[str, Any], params: Mapping[str, Any], geometry: Mapping[str, float] | None
) -> dict[str, Any]:
    """``solver_params`` and the data block's geometry; a susceptibility method states none."""
    if not returns_susceptibility(meta):
        return dict(params)
    if stated := sorted(GEOMETRY_PARAMETERS & set(params)):
        raise ValueError(
            f"classical_recon: {meta['name']!r} takes {stated} from data.quantitative."
            "voxel_size_mm and field_direction; remove them from "
            "model.model_kwargs.solver_params."
        )
    if geometry is None:
        raise ValueError(
            f"classical_recon: {meta['name']!r} needs data.quantitative.voxel_size_mm and "
            "field_direction; the solver's defaults are not assumed."
        )
    taken = {k: v for k, v in geometry.items() if k in meta["parameters"]}
    return {**params, **taken}


def scored_map_record(meta: Mapping[str, Any]) -> dict[str, str]:
    """What provenance says of the score of a map known up to a constant."""
    if not returns_susceptibility(meta):
        return {}
    return {"scored_maps": "mean over the scored region removed per volume, output and reference"}


def _as_volume(x: torch.Tensor | None, name: str, what: str = "region mask") -> torch.Tensor:
    """The loader's ``[B, 1, H, W, D]`` as the solver's ``[B, D, H, W]``."""
    if x is None:
        raise ValueError(f"classical_recon: {name!r} needs the {what} of its volume.")
    if x.ndim != 5 or x.shape[1] != 1:
        raise ValueError(
            f"classical_recon: {name!r} solves volumes [B, 1, H, W, D] (model.spatial_dims: 3); "
            f"got {tuple(x.shape)}."
        )
    return x[:, 0].movedim(-1, 1)


def solve_volume(
    model: Any,
    x: torch.Tensor,
    mask: torch.Tensor | None,
    arrays: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """``x`` solved inside ``mask``, both ``[B, 1, H, W, D]``: its maps ``[B, H, W, D]`` by name,
    ``valid`` inside the mask. A method in radians gets ``x`` scaled and its maps scaled back."""
    region = _as_volume(mask, model.method)
    volume = _as_volume(x, model.method).to(torch.complex64)
    scale = model.phase_scale
    weights = {}
    if "magnitude" in model.array_names:
        magnitude = _as_volume((arrays or {}).get("magnitude"), model.method, "magnitude")
        weights = {"weights": magnitude.float().square()}
    if scale is not None:
        volume = volume * scale
    solved = model.reconstruct(volume, mask=region, **weights).outputs
    if scale is not None:
        solved = {n: v / scale for n, v in solved.items()}
    outputs = {**solved, "valid": region}
    return {name: value.movedim(1, -1) for name, value in outputs.items()}


def geometry_parameters(
    voxel_size_mm: Sequence[float], field_direction: Sequence[float]
) -> dict[str, float]:
    """A volume's ``(row, column, slice)`` geometry under the solver's parameter names."""
    axes = ("y", "x", "z")
    return {
        **{f"voxel_{a}": float(v) for a, v in zip(axes, voxel_size_mm, strict=True)},
        **{f"b0_{a}": float(v) for a, v in zip(axes, field_direction, strict=True)},
    }


#: The solver's names for that geometry.
GEOMETRY_PARAMETERS = frozenset(geometry_parameters((1, 1, 1), (0, 0, 1)))


def without_region_mean(x: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """``x`` minus, per item, its mean over ``region`` (zero for an empty region), at every voxel.
    One rule for output and reference, so a constant added to either cannot change a score."""
    mean = x.double().where(region, torch.nan).flatten(1).nanmean(1).nan_to_num(0.0)
    return (x.double() - mean.view(-1, *[1] * (x.ndim - 1))).to(x.dtype)
