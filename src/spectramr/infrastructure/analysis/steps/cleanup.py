"""Clean-up of acquired images: bias field, ringing, faces and susceptibility distortion."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import data, library

Axis = Literal[0, 1, 2]
Count = Annotated[int, Field(ge=0)]
Size = Annotated[int, Field(ge=1)]


class N4Options(AnalysisOptions):
    shrink: int = Field(default=4, ge=1)
    mesh: tuple[Size, Size, Size] = (1, 1, 1)
    iterations: tuple[Count, ...] = Field(default=(50, 50, 50, 50), min_length=1)
    tolerance: float = Field(default=1e-3, ge=0)
    fwhm: float = Field(default=0.15, gt=0)
    noise: float = Field(default=0.01, gt=0)
    bins: int = Field(default=200, ge=8)


@register_analysis(
    "n4",
    options=N4Options,
    reads={"image": "volume", "mask?": "mask", "weights?": "volume"},
    writes={"image": "volume", "field": "volume"},
    uses=("cleanup.n4",),
)
def n4(o: N4Options, image: Any, mask: Any = None, weights: Any = None) -> dict[str, Any]:
    """Divide out the smooth bias field of a magnitude volume; give a mask of the head."""
    done = library("cleanup").n4(image.data, data(mask), data(weights), **o.kw())
    return {"image": image.like(done.image), "field": image.like(done.field)}


class UnringOptions(AnalysisOptions):
    #: The two in-plane voxel axes of the acquisition.
    axes: tuple[Axis, Axis]
    shifts: int = Field(default=20, ge=1)
    window: tuple[int, int] = (1, 3)

    @model_validator(mode="after")
    def _pairs(self) -> UnringOptions:
        if self.axes[0] == self.axes[1]:
            raise ValueError("axes must be two different axes")
        if not 1 <= self.window[0] <= self.window[1]:
            raise ValueError("window must be (first, last) with 1 <= first <= last")
        return self


@register_analysis(
    "unring",
    options=UnringOptions,
    reads={"image": "volume|series"},
    writes={"image": "same:image"},
    uses=("cleanup.unring",),
)
def unring(o: UnringOptions, image: Any) -> dict[str, Any]:
    """Remove Gibbs ringing; not valid after partial Fourier or zero-filled interpolation."""
    return {"image": image.like(library("cleanup").unring(image.data, **o.kw()))}


class DefaceOptions(AnalysisOptions):
    margin_mm: float = Field(default=5.0, ge=0)
    angle_deg: float = Field(default=20.0, ge=0, lt=90)
    fill: float = 0.0


@register_analysis(
    "deface",
    options=DefaceOptions,
    reads={"image": "volume", "brain?": "mask"},
    writes={"image": "volume", "removed": "mask"},
    uses=("cleanup.deface",),
)
def deface(o: DefaceOptions, image: Any, brain: Any = None) -> dict[str, Any]:
    """Clear the face of a head volume. Not a certified anonymisation: look at the result."""
    done = library("cleanup").deface(image.data, image.grid, data(brain), **o.kw())
    return {"image": image.like(done.image), "removed": image.like(done.removed)}


#: ``(blur, knot spacing, steps)`` in voxels.
Refinement = tuple[Annotated[float, Field(ge=0)], Annotated[float, Field(ge=1)], Count]


class SusceptibilityOptions(AnalysisOptions):
    #: The voxel axis of phase encoding.
    axis: Axis
    #: Coarsest first.
    levels: tuple[Refinement, ...] | None = Field(default=None, min_length=1)
    smooth: float = Field(default=0.02, ge=0)


@register_analysis(
    "estimate_susceptibility",
    options=SusceptibilityOptions,
    reads={"up": "volume", "down": "volume"},
    writes=dict.fromkeys(("image", "field", "up", "down"), "volume"),
    uses=("cleanup.estimate_susceptibility",),
)
def estimate_susceptibility(o: SusceptibilityOptions, up: Any, down: Any) -> dict[str, Any]:
    """The displacement field (voxels) of two volumes with opposite phase encoding."""
    done = library("cleanup").estimate_susceptibility(up.data, down.data, **o.kw())
    return {n: up.like(getattr(done, n)) for n in ("image", "field", "up", "down")}


class UnwarpOptions(AnalysisOptions):
    axis: Axis
    #: 1 for images phase-encoded as ``up`` of the estimate, -1 as ``down``.
    polarity: Literal[1, -1] = 1


@register_analysis(
    "unwarp",
    options=UnwarpOptions,
    reads={"image": "volume|series", "field": "volume"},
    writes={"image": "same:image"},
    uses=("cleanup.unwarp",),
)
def unwarp(o: UnwarpOptions, image: Any, field: Any) -> dict[str, Any]:
    """Correct a volume or a series by the field of ``estimate_susceptibility``."""
    return {"image": image.last(library("cleanup").unwarp(image.first, field.data, **o.kw()))}
