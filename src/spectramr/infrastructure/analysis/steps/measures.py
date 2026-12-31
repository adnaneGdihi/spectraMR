"""Measurements from label and velocity maps. Nothing here segments, and none is clinical."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from pydantic import Field

from spectramr.data.analysis import Table
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import library

_NOTICE = {"notice": "Research calculations, not clinical measurements."}


class OrganOptions(AnalysisOptions):
    #: None measures every label but 0; one of these that is absent raises.
    ids: tuple[int, ...] | None = Field(default=None, min_length=1)


@register_analysis(
    "organ_measures",
    options=OrganOptions,
    reads={"labels": "labels"},
    writes={"organs": "table", "report": "json"},
    uses=("measures.organ_measures",),
)
def organ_measures(o: OrganOptions, labels: Any) -> dict[str, Any]:
    """Volume, surface, position and widths of every label."""
    found = library("measures").organ_measures(labels.data, labels.affine, **o.kw())
    scalars = ("voxels", "volume_ml", "surface_mm2")
    columns = {n: tuple(getattr(organ, n) for organ in found.values()) for n in scalars}
    report = {**_NOTICE, "organs": {label: asdict(organ) for label, organ in found.items()}}
    return {"organs": Table({"label": tuple(found), **columns}), "report": report}


class VentricleOptions(AnalysisOptions):
    blood: int = Field(ge=1)
    myocardium: int | None = Field(default=None, ge=1)
    heart_rate_bpm: float | None = Field(default=None, gt=0)


@register_analysis(
    "ventricle_function",
    options=VentricleOptions,
    reads={"labels": "label_series"},
    writes={"volumes": "table", "report": "json"},
    uses=("measures.ventricle_function",),
)
def ventricle_function(o: VentricleOptions, labels: Any) -> dict[str, Any]:
    """Volumes of one ventricle over the beat, stroke volume, ejection fraction and mass."""
    found = asdict(library("measures").ventricle_function(labels.data, labels.affine, **o.kw()))
    volumes = Table.of(("volume_ml",), found.pop("volumes_ml")[:, None])
    return {"volumes": volumes, "report": {**_NOTICE, **found}}


class WallOptions(AnalysisOptions):
    blood: int = Field(ge=1)
    myocardium: int = Field(ge=1)
    right_blood: int = Field(ge=1)
    #: The end of the slice axis at the base of the heart.
    base: Literal["first", "last"]


@register_analysis(
    "wall_thickness",
    options=WallOptions,
    reads={"labels": "labels"},
    writes={"segments": "table"},
    uses=("measures.SEGMENTS", "measures.wall_thickness"),
)
def wall_thickness(o: WallOptions, labels: Any) -> dict[str, Any]:
    """The left ventricle's wall in the 16 segments of the American Heart Association, mm."""
    found = library("measures").wall_thickness(labels.data, labels.affine, **o.kw())
    names = tuple(library("measures").SEGMENTS[number - 1] for number in found)
    columns = {"segment": tuple(found), "name": names, "thickness_mm": tuple(found.values())}
    return {"segments": Table(columns)}


class VesselOptions(AnalysisOptions):
    #: The beat that the frames divide evenly.
    period_ms: float = Field(gt=0)


def _one_slice(shape: tuple[int, ...]) -> None:
    if shape[2] != 1:
        raise ValueError(f"the velocity must be one slice (X, Y, 1, T), got {shape}")


def _check_vessel(o: VesselOptions, given: Mapping[str, Any], counts: Any) -> None:
    if "velocity" in given:
        _one_slice(given["velocity"].shape)


@register_analysis(
    "vessel_flow_measures",
    options=VesselOptions,
    reads={"velocity": "series", "lumen": "mask|mask_series"},
    writes={"frames": "table", "report": "json"},
    uses=("measures.vessel_flow_measures",),
    check=_check_vessel,
)
def vessel_flow_measures(o: VesselOptions, velocity: Any, lumen: Any) -> dict[str, Any]:
    """Flow through a vessel from one slice of through-plane velocity in cm/s over a beat."""
    _one_slice(velocity.shape)
    edges = velocity.affine[:3, :3]
    area = float(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1])))
    found = asdict(
        library("measures").vessel_flow_measures(
            velocity.first[..., 0], lumen.first[..., 0], pixel_area_mm2=area, period_ms=o.period_ms
        )
    )
    names = ("flow_ml_s", "mean_cm_s", "peak_cm_s", "area_mm2")
    frames = Table.of(names, np.stack([found.pop(n) for n in names], axis=1))
    return {"frames": frames, "report": {**_NOTICE, **found}}
