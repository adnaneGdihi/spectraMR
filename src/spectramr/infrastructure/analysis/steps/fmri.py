"""Preparation and quality of a functional series."""

from __future__ import annotations

from collections.abc import Mapping, Set
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from spectramr.data.analysis import Table
from spectramr.data.readers.slice_times import SliceTimes, header_slice_times, sidecar_slice_times
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._levels import Registering
from spectramr.infrastructure.analysis.steps._library import data, library


class SliceTimingOptions(AnalysisOptions):
    #: Seconds after the start of the volume; None reads the sidecar's SliceTiming or the header.
    slice_times_s: tuple[Annotated[float, Field(ge=0)], ...] | None = Field(
        default=None, min_length=1
    )
    slice_axis: Literal[0, 1, 2] | None = None
    #: The time every slice is shifted to; None is midway between the first and the last slice.
    reference_s: float | None = Field(default=None, ge=0)


def _slice_rule(o: SliceTimingOptions, ports: Set[str]) -> None:
    if "sidecar" in ports and o.slice_times_s is not None:
        raise ValueError("give slice_times_s or a sidecar, not both")
    if o.slice_times_s is not None and o.slice_axis is None:
        raise ValueError("slice times need slice_axis, the voxel axis they run along")


def _slice_times(o: SliceTimingOptions, series: Any, sidecar: Any) -> SliceTimes:
    """The times and their axis, by the options, the sidecar or the header of ``series``."""
    axis = o.slice_axis
    if sidecar is not None:
        return sidecar_slice_times(sidecar, axis, "the sidecar")
    if o.slice_times_s is not None and axis is not None:  # _slice_rule asks for the axis
        return SliceTimes(o.slice_times_s, axis, None)
    read = library("fmri").slice_times_from_header
    return header_slice_times(read, series.header, series.shape, axis, "the header")


def _check_slice_times(o: SliceTimingOptions, given: Mapping[str, Any], counts: Any) -> None:
    if "series" not in given:
        return  # made by an earlier step
    series = given["series"]
    times = _slice_times(o, series, given.get("sidecar"))
    slices = series.shape[times.axis]
    if len(times.seconds) != slices:
        raise ValueError(f"{len(times.seconds)} slice times for the {slices} slices")
    stated = (*times.seconds, o.reference_s)
    late = [t for t in stated if t is not None and not 0 <= t < series.tr_s]
    if late:
        raise ValueError(f"times {late} lie outside the repetition time, {series.tr_s} s")


@register_analysis(
    "slice_timing",
    options=SliceTimingOptions,
    reads={"series": "series", "sidecar?": "json"},
    writes={"series": "same:series"},
    uses=("fmri.correct_slice_timing", "fmri.slice_times_from_header"),
    needs_tr="series",
    rule=_slice_rule,
    check=_check_slice_times,
)
def slice_timing(o: SliceTimingOptions, series: Any, sidecar: Any = None) -> dict[str, Any]:
    """Shift every voxel's course as if its volume had been acquired at one time."""
    times = _slice_times(o, series, sidecar)
    reference = times.middle_s if o.reference_s is None else o.reference_s
    out = library("fmri").correct_slice_timing(
        series.data,
        np.asarray(times.seconds, dtype=np.float64),
        series.tr_s,
        slice_axis=times.axis,
        reference_s=reference,
    )
    return {"series": series.like(out, reference_s=reference)}


class MotionOptions(Registering):
    reference: int | None = Field(default=None, ge=0)
    metric: Literal["mutual_information", "mean_squares"] = "mutual_information"
    interpolation: Literal["linear", "nearest", "bspline"] = "bspline"
    #: The sphere on which framewise displacement measures rotations.
    radius_mm: float = Field(default=50.0, gt=0)


def _check_reference(o: Any, given: Mapping[str, Any], counts: Any) -> None:
    if o.reference is not None and "series" in given and o.reference >= given["series"].shape[-1]:
        raise ValueError(f"reference {o.reference}: there are {given['series'].shape[-1]} volumes")


MOTION = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")


@register_analysis(
    "motion_correct",
    options=MotionOptions,
    reads={"series": "series"},
    writes={
        "series": "same:series",
        "covered": "mask",
        "parameters": "table",
        "framewise_displacement": "table",
    },
    uses=("fmri.correct_motion", "fmri.framewise_displacement", "spatial.Level"),
    check=_check_reference,
)
def motion_correct(o: MotionOptions, series: Any) -> dict[str, Any]:
    """Lay every volume over a reference volume; mm and rad about the centre of the field of view."""
    moved = library("fmri").correct_motion(series.data, series.grid, **o.kw("radius_mm"))
    displaced = library("fmri").framewise_displacement(
        moved.parameters, angles="rad", radius_mm=o.radius_mm
    )
    return {
        "series": series.like(moved.series),
        "covered": series.like(moved.covered),
        "parameters": Table.of(MOTION, moved.parameters),
        "framewise_displacement": Table.of(("framewise_displacement",), displaced[:, None]),
    }


class SmoothOptions(AnalysisOptions):
    fwhm_mm: float = Field(gt=0)


@register_analysis(
    "smooth",
    options=SmoothOptions,
    reads={"image": "volume|series", "mask?": "mask"},
    writes={"image": "same:image"},
    uses=("fmri.smooth",),
)
def smooth(o: SmoothOptions, image: Any, mask: Any = None) -> dict[str, Any]:
    """Gaussian smoothing in space, inside the mask alone when there is one."""
    out = library("fmri").smooth(image.data, image.grid, o.fwhm_mm, mask=data(mask))
    return {"image": image.like(out)}


@register_analysis(
    "quality",
    reads={"series": "series", "mask?": "mask"},
    writes={"tsnr": "volume", "dvars": "table"},
    uses=("fmri.dvars", "fmri.tsnr"),
)
def quality(o: AnalysisOptions, series: Any, mask: Any = None) -> dict[str, Any]:
    """Temporal signal-to-noise ratio per voxel and DVARS per volume."""
    change = library("fmri").dvars(series.data, data(mask))
    return {
        "tsnr": series.like(library("fmri").tsnr(series.data)),
        "dvars": Table.of(("dvars",), change[:, None]),
    }


def check_confounds(o: Any, given: Mapping[str, Any], counts: Any) -> None:
    """One row of numbers per volume."""
    if "confounds" not in given:
        return
    rows = given["confounds"].matrix()
    if not np.isfinite(rows).all():
        raise ValueError("the confounds hold a number that is not finite")
    if "series" in given and len(rows) != given["series"].shape[-1]:
        raise ValueError(f"{len(rows)} confound rows for {given['series'].shape[-1]} volumes")


@register_analysis(
    "seed_correlation",
    reads={"series": "series", "seed": "mask", "confounds?": "table"},
    writes={"correlation": "volume"},
    uses=("fmri.seed_correlation",),
    check=check_confounds,
)
def seed_correlation(
    o: AnalysisOptions, series: Any, seed: Any, confounds: Any = None
) -> dict[str, Any]:
    """The correlation of every voxel with the mean course of the seed voxels."""
    extra = None if confounds is None else series.data.new_tensor(confounds.matrix())
    r = library("fmri").seed_correlation(series.data, seed.data, confounds=extra)
    return {"correlation": series.like(r)}
