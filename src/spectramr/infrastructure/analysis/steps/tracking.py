"""Fibre directions and streamlines."""

from __future__ import annotations

from typing import Any

import torch
from pydantic import Field, model_validator

from spectramr.data.analysis import Streamlines
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import data, library


class PeaksOptions(AnalysisOptions):
    count: int = Field(default=3, ge=1)
    relative: float = Field(default=0.1, ge=0, lt=1)
    separation: float = Field(default=25.0, ge=0, lt=90)


@register_analysis(
    "peaks",
    options=PeaksOptions,
    reads={"fod": "harmonics"},
    writes={"peaks": "peaks"},
    uses=("diffusion.peaks",),
)
def peaks(o: PeaksOptions, fod: Any) -> dict[str, Any]:
    """The largest maxima of the fibre orientation distribution, x y z of each in turn."""
    found = library("diffusion").peaks(fod.first, **o.kw())
    return {"peaks": fod.last(found.flatten(0, 1))}


class TrackOptions(AnalysisOptions):
    #: mm; None is half the smallest voxel.
    step: float | None = Field(default=None, gt=0)
    max_angle: float = Field(default=45.0, gt=0, lt=90)
    cutoff: float = Field(default=0.1, ge=0)
    min_length: float = Field(default=0.0, ge=0)
    max_length: float = Field(default=250.0, gt=0)

    @model_validator(mode="after")
    def _lengths_are_in_order(self) -> TrackOptions:
        if self.max_length < max(self.min_length, self.step or 0):
            raise ValueError("max_length may not be below min_length or step")
        return self


class TrackFodOptions(TrackOptions):
    seed: int = Field(ge=0)
    per_voxel: int = Field(default=1, ge=1)


_TRACK_READS = {"seeds": "mask", "mask?": "mask"}
_TRACK_WRITES = {"streamlines": "streamlines", "report": "json"}


def _results(field: Any, points: Any, lengths: Any) -> dict[str, Any]:
    counts = lengths.double()
    report = {
        "streamlines": len(lengths),
        "mean_points": counts.mean() if len(lengths) else None,
        "longest_points": counts.max() if len(lengths) else None,
    }
    return {"streamlines": Streamlines(points, lengths, field.grid), "report": report}


@register_analysis(
    "track",
    options=TrackOptions,
    reads={"peaks": "peaks", **_TRACK_READS},
    writes=_TRACK_WRITES,
    uses=("diffusion.track",),
)
def track(o: TrackOptions, peaks: Any, seeds: Any, mask: Any = None) -> dict[str, Any]:
    """Deterministic streamlines from the centre of every seed voxel."""
    found = library("diffusion").track(
        peaks.first.unflatten(0, (-1, 3)), torch.nonzero(seeds.data).double(), peaks.grid,
        mask=data(mask), **o.kw(),
    )  # fmt: skip
    return _results(peaks, *found)


@register_analysis(
    "track_fod",
    options=TrackFodOptions,
    reads={"fod": "harmonics", **_TRACK_READS},
    writes=_TRACK_WRITES,
    uses=("diffusion.track_fod",),
)
def track_fod(o: TrackFodOptions, fod: Any, seeds: Any, mask: Any = None) -> dict[str, Any]:
    """Probabilistic streamlines, ``per_voxel`` from the centre of every seed voxel."""
    starts = torch.nonzero(seeds.data).double().repeat_interleave(o.per_voxel, 0)
    found = library("diffusion").track_fod(
        fod.first, starts, fod.grid,
        mask=data(mask), **o.kw("per_voxel"),
    )  # fmt: skip
    return _results(fod, *found)
