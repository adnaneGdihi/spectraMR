"""What the declared clean-up, series and template steps refuse at load (``DECLARED_CHECKS``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from spectramr.data.chain.declared_spatial import check_needs_image
from spectramr.data.chain.registry import get_transform
from spectramr.data.chain.stages import StagePlacement, placement_index
from spectramr.data.layout import ROUTE_LAYOUTS
from spectramr.data.plane.project.slice_timing import SliceTimingCorrection

__all__ = ["VOLUME_CHECKS"]

_NEW_GRID = ("normalise_to_template", "register_to_reference")
_RESAMPLE = (
    *_NEW_GRID,
    "diffusion_motion_correction",
    "series_motion_correction",
    "spatial_smoothing",
    "susceptibility_unwarp",
)
#: Step -> the steps it may not follow, and what they take away from it.
_NOT_AFTER = {
    "gibbs_unringing": (_RESAMPLE, "voxels as they were acquired"),
    "slice_timing_correction": (_NEW_GRID, "slices as they were acquired"),
    "susceptibility_unwarp": (_NEW_GRID, "a voxel axis along the phase-encode direction"),
}


def _in_order(name: str, config: Any) -> None:
    before = [n for n, _ in config.extra_transforms]
    early, needs = _NOT_AFTER.get(name, ((), ""))
    last = len(before) - 1 - before[::-1].index(name)
    found = [n for n in before[:last] if n in early]
    if found:
        raise ValueError(
            f"{name} [declared_too_late]: it needs {needs}; declare it before {found}."
        )


def _target_choice(name: str, kwargs: Mapping[str, Any], config: Any) -> None:
    if config.dataset_type == "fmri" and kwargs.get("target") is None:
        raise ValueError(
            f"{name} [target_undeclared]: dataset_type fmri serves a target series beside the "
            "input; say in `target` what happens to it."
        )


def _repetition(name: str, kwargs: Mapping[str, Any], config: Any) -> None:
    tr = config.repetition_time_s
    if tr is None:
        return
    declared = kwargs.get("tr_s")
    if declared is not None and abs(declared - tr) > 1e-3 * tr:
        raise ValueError(
            f"{name} [repetition_time]: tr_s {declared} contradicts data.fmri.tr_seconds {tr}."
        )
    SliceTimingCorrection(**kwargs).check_within(tr, "data.fmri.tr_seconds")


def _directions(name: str, kwargs: Mapping[str, Any], config: Any) -> None:
    fields = getattr(config.acquisition_metadata_config, "fields", None) or []
    if not {"b_value", "bvec"} <= set(fields):
        raise ValueError(
            f"{name} [no_gradient_table]: it turns the gradient directions with the head; declare "
            "data.acquisition_metadata with enabled: true and fields: [b_value, bvec]."
        )


def _by_file_direction(name: str, kwargs: Mapping[str, Any], config: Any) -> None:
    layout = ROUTE_LAYOUTS.get(str(config.dataset_type))
    if layout is None or not layout.file_affine:
        served = sorted(r for r, row in ROUTE_LAYOUTS.items() if row.file_affine)
        raise ValueError(
            f"{name} [no_file_affine]: dataset_type {config.dataset_type} does not give each image "
            f"the affine of its own file, so nothing says its direction; it serves {served}."
        )
    before = [n for n, _ in config.extra_transforms]
    if before.count(name) > 1:
        raise ValueError(f"{name} [declared_twice]: declare it once.")
    slot = placement_index(StagePlacement.HEAD_AUGMENTATION)
    early = [
        n
        for n in before[: before.index(name)]
        if placement_index(get_transform(n).placement) <= slot
    ]
    if early:
        raise ValueError(
            f"{name} [declared_too_late]: {early} would run on the axes of the file; declare it first."
        )


_MORE: dict[str, tuple[Callable[[str, Mapping[str, Any], Any], None], ...]] = {
    "canonical_orientation": (_by_file_direction,),
    "deface": (),
    "diffusion_motion_correction": (_directions,),
    "gibbs_unringing": (),
    "n4_bias_correction": (),
    "normalise_to_template": (),
    "series_motion_correction": (_target_choice,),
    "slice_timing_correction": (_target_choice, _repetition),
    "spatial_smoothing": (),
    "susceptibility_unwarp": (),
}


def _check(name: str) -> Callable[[Mapping[str, Any], Any], None]:
    needs_image = check_needs_image(name)

    def check(kwargs: Mapping[str, Any], config: Any) -> None:
        needs_image(kwargs, config)
        _in_order(name, config)
        for more in _MORE[name]:
            more(name, kwargs, config)

    return check


#: Declared name -> check of its kwargs, merged into ``DECLARED_CHECKS``.
VOLUME_CHECKS = {name: _check(name) for name in _MORE}
