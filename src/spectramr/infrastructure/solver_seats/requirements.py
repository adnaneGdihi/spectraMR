"""What a solver's row asks of an arm's loader: arrays, coupled axes, coil maps, mask and scale.

The one owner of these rules, for ``classical_recon`` and for every seat of ``physics.solvers``. Each
function returns ``(yaml key, message)`` per requirement the config does not meet.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.loader_mask_rules import loader_draws_line_mask
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.infrastructure.builders.directors.infer_split import masking_transforms
from spectramr.infrastructure.solver_seats.masks import DrawnMask, drawn_masks, mask_defects
from spectramr.models.generators.classical_recon_arrays import ARRAY_OWNERS
from spectramr.models.generators.classical_recon_axes import axis_owner
from spectramr.models.generators.classical_recon_outputs import required_arrays

__all__ = [
    "array_defects",
    "axis_defects",
    "map_defects",
    "partial_fourier_defects",
    "regime_defects",
    "sampling_defects",
    "scale_defects",
    "serves_maps",
]

Defects = list[tuple[str, str]]

#: ``complementary_rep_masking`` leaves out columns: the solver's name for that axis.
_COLUMNS = "w"


def array_defects(data: Any, meta: Mapping[str, Any]) -> Defects:
    """The method's own arrays whose owner the arm does not declare."""
    owners = [(n, ARRAY_OWNERS.get(n)) for n in required_arrays(meta)]
    return [
        (owner.key, f"{meta['name']} requires {array!r}: set {owner.key}.")
        for array, owner in owners
        if owner is not None and not owner.declared(data)
    ]


def axis_defects(data: Any, meta: Mapping[str, Any]) -> Defects:
    """The coupled axes the arm's loader does not serve as their own dim."""
    out: Defects = []
    for axis in meta["coupled"]:
        route = axis_owner(axis, meta["input_domain"])
        if route is None:
            out.append(
                (
                    "data.dataset_type",
                    f"{meta['name']} solves {axis!r} together and no loader delivers that axis to a "
                    f"{meta['input_domain']} method.",
                )
            )
        elif not route.declared(data):
            message = f"{meta['name']} requires {axis!r}: set {route.key}."
            out.append(("data.dataset_type", message))
    return out


def serves_maps(data: Any) -> bool:
    """The loader puts coil maps on the batch."""
    transforms = [t.name for t in (data.processing.transforms or [])]
    return data.coil_maps_root is not None or "espirit_sensitivity" in transforms


def map_defects(data: Any, meta: Mapping[str, Any]) -> Defects:
    """A method that reads coil maps on an arm whose loader serves none."""
    if "maps" not in meta["required"] or serves_maps(data):
        return []
    message = (
        f"{meta['name']} requires coil maps: declare data.coil_maps_root or the "
        "`espirit_sensitivity` transform."
    )
    return [("data.coil_maps_root", message)]


def sampling_defects(
    settings: Any,
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    coils: int | None,
    where: str = "model.model_kwargs.solver_params",
) -> Defects:
    """The drawn masks against the row's sampling, centre block, R over the coils and lines."""
    loader_draws = loader_draws_line_mask(settings)
    masks, refused = drawn_masks(settings, loader_draws)
    out = refused + mask_defects(masks, dict(meta), coils)
    out += partial_fourier_defects(settings, masks, dict(meta), params, where)
    if not (masking_transforms(settings) or loader_draws):
        message = (
            f"{meta['name']} requires the sampling mask and nothing here undersamples: add a "
            "masking transform, or data.trajectory: cartesian with "
            "undersampling.base_acceleration above 1."
        )
        out.append(("data.processing.transforms", message))
    return out


def _fewest_acquired(settings: Any) -> int | None:
    """The smallest declared count of acquired lines over the arm's contrasts, if one is."""
    acquisition = settings.data.acquisition
    lines = None if acquisition is None else acquisition.acquired_pe_lines
    if isinstance(lines, dict):
        return min(lines.values())
    return lines if isinstance(lines, int) else None


def partial_fourier_defects(
    settings: Any,
    masks: list[DrawnMask],
    meta: dict[str, Any],
    params: Mapping[str, Any],
    where: str = "model.model_kwargs.solver_params",
) -> Defects:
    """The block's axis and length against what the solve would raise on; ``params`` are the
    solver's, stated at the yaml key ``where``."""
    if meta["sampling"] != "partial_fourier":
        return []
    out: Defects = []
    axis = params.get("pe_axis")
    if axis != _COLUMNS:
        out.append(
            (
                f"{where}.pe_axis",
                f"{meta['name']}: the loader's block leaves out columns: set pe_axis: {_COLUMNS}, "
                f"got {axis!r}.",
            )
        )
    acquired, grid = _fewest_acquired(settings), settings.data.sampling.patch_size[1]
    for m in masks:
        if m.fraction is None or acquired is None:
            continue
        # ``partial_fourier_support``: the run must be longer than half the plane's axis.
        lines = round(acquired * m.fraction)
        if lines <= grid // 2:
            out.append(
                (
                    f"{m.key}.pattern.fraction",
                    f"{meta['name']} needs more than {grid // 2} sampled lines of {grid}: "
                    f"fraction {m.fraction:g} of the {acquired} acquired lines is {lines}. "
                    "Raise it.",
                )
            )
    return out


def regime_defects(settings: Any, meta: Mapping[str, Any], who: str) -> Defects:
    """A method, called ``who`` here, whose row does not list the arm's workflow."""
    regime = None if settings.workflow is None else settings.workflow.regime
    if regime is None or regime.value in meta["workflows"]:
        return []
    message = (
        f"{who} serves {meta['workflows']}, not workflow.regime {regime.value!r}: choose such a "
        "method or correct the regime."
    )
    return [("workflow.regime", message)]


def scale_defects(settings: Any, meta: Mapping[str, Any]) -> Defects:
    """Log-compressed k-space, on which no linear model holds."""
    if not NormalizationPlan.from_config(settings).kspace.log_compressed:
        return []
    message = (
        f"{meta['name']} solves in linear k-space: set data.processing.enable_log_scaling: false."
    )
    return [("data.processing.enable_log_scaling", message)]
