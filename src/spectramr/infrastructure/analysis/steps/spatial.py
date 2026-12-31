"""Brain masks, registration, templates and labels.

A transform maps a point of the fixed image to the moving one, in LPS mm; a displacement is on the
grid of the image that is resampled onto.
"""

from __future__ import annotations

from collections.abc import Set
from typing import Annotated, Any, Literal

from pydantic import Field

from spectramr.data.analysis import Table
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._levels import Registering
from spectramr.infrastructure.analysis.steps._library import data, library

Interpolation = Literal["linear", "nearest", "bspline"]


class BrainMaskOptions(AnalysisOptions):
    threshold: float = Field(default=0.5, gt=0, lt=1)
    smoothness: float = Field(default=2.0, gt=0)
    iterations: int = Field(default=1000, ge=1)
    #: What lies further below the top of the head is air; None keeps it.
    height_mm: float | None = Field(default=150.0, gt=0)


@register_analysis(
    "brain_mask",
    options=BrainMaskOptions,
    reads={"image": "volume"},
    writes={"mask": "mask"},
    uses=("spatial.brain_mask",),
)
def brain_mask(o: BrainMaskOptions, image: Any) -> dict[str, Any]:
    """The brain of a head volume. Look at the mask before using it."""
    return {"mask": image.like(library("spatial").brain_mask(image.data, image.grid, **o.kw()))}


class RegisterOptions(Registering):
    kind: Literal["translation", "rigid", "affine"] = "rigid"
    metric: Literal["mutual_information", "mean_squares"] = "mutual_information"
    #: How the moving image is laid on the fixed grid afterwards.
    interpolation: Interpolation = "linear"


@register_analysis(
    "register",
    options=RegisterOptions,
    reads={"fixed": "volume", "moving": "volume", "initial?": "transform"},
    writes={"transform": "transform", "image": "volume", "report": "json"},
    uses=("spatial.Level", "spatial.register", "spatial.resample_to"),
    grids={"moving": "moving"},
)
def register(o: RegisterOptions, fixed: Any, moving: Any, initial: Any = None) -> dict[str, Any]:
    """Lay ``moving`` over ``fixed`` by one matrix."""
    done = library("spatial").register(
        fixed.data, fixed.grid, moving.data, moving.grid, initial=initial, **o.kw("interpolation")
    )
    laid = library("spatial").resample_to(
        moving.data, moving.grid, fixed.grid, done.matrix, interpolation=o.interpolation
    )
    report = {"similarity": done.similarity, "overlap": done.overlap}
    return {"transform": done.matrix, "image": fixed.like(laid), "report": report}


class TemplateOptions(AnalysisOptions):
    iterations: tuple[Annotated[int, Field(ge=0)], ...] = Field(
        default=(100, 100, 50), min_length=1
    )
    smoothing_mm: float | None = Field(default=None, gt=0)
    radius: int = Field(default=2, ge=1)


def _check_masks(o: TemplateOptions, ports: Set[str]) -> None:
    if "scan_mask" in ports and "template_mask" not in ports:
        raise ValueError("scan_mask needs template_mask beside it")


@register_analysis(
    "to_template",
    options=TemplateOptions,
    reads={
        "scan": "volume",
        "template": "volume",
        "scan_mask?": "mask",
        "template_mask?": "mask",
    },
    writes={
        "image": "volume",
        "transform": "transform",
        "displacement": "displacement",
        "inverse_transform": "transform",
        "inverse_displacement": "displacement",
        "report": "json",
    },
    uses=("spatial.to_template",),
    rule=_check_masks,
    grids={"template": "template", "template_mask": "template"},
)
def to_template(
    o: TemplateOptions, scan: Any, template: Any, scan_mask: Any = None, template_mask: Any = None
) -> dict[str, Any]:
    """Bring a head scan to a template; the inverse pair carries the template's labels back."""
    done = library("spatial").to_template(
        scan.data, scan.grid, template.data, template.grid,
        scan_mask=data(scan_mask), template_mask=data(template_mask), **o.kw(),
    )  # fmt: skip
    scores = ("correlation_affine", "correlation", "dice_affine", "dice", "min_jacobian")
    return {
        "image": template.like(done.to_template(scan.data)),
        "transform": done.matrix,
        "displacement": template.last(done.displacement),
        "inverse_transform": done.inverse_matrix,
        "inverse_displacement": scan.last(done.inverse_displacement),
        "report": {n: getattr(done, n) for n in scores},
    }


_CARRY = {"reference": "volume", "transform?": "transform", "displacement?": "displacement"}


class ResampleOptions(AnalysisOptions):
    interpolation: Interpolation = "linear"
    default: float = 0.0


def _check_displaced(o: ResampleOptions, ports: Set[str]) -> None:
    if o.interpolation == "bspline" and "displacement" in ports:
        raise ValueError("bspline does not take a displacement; use linear or nearest")


@register_analysis(
    "resample",
    options=ResampleOptions,
    reads={"image": "volume|series", **_CARRY},
    writes={"image": "same:image"},
    uses=("spatial.resample_to",),
    rule=_check_displaced,
    grids={"image": "image"},
)
def resample(
    o: ResampleOptions, image: Any, reference: Any, transform: Any = None, displacement: Any = None
) -> dict[str, Any]:
    """Carry a volume or a series onto the grid of ``reference``, as a registration found it."""
    out = library("spatial").resample_to(
        image.first, image.grid, reference.grid, transform,
        displacement=None if displacement is None else displacement.first, **o.kw(),
    )  # fmt: skip
    return {"image": image.last(out, affine=reference.affine)}


class TransferOptions(AnalysisOptions):
    method: Literal["linear", "nearest"] = "linear"


@register_analysis(
    "transfer_labels",
    options=TransferOptions,
    reads={"labels": "labels", **_CARRY},
    writes={"labels": "labels"},
    uses=("spatial.transfer_labels",),
    grids={"labels": "labels"},
)
def transfer_labels(
    o: TransferOptions, labels: Any, reference: Any, transform: Any = None, displacement: Any = None
) -> dict[str, Any]:
    """Carry a label map onto the grid of ``reference``."""
    carried = library("spatial").transfer_labels(
        labels.data, labels.grid, reference.grid, transform,
        displacement=None if displacement is None else displacement.first, **o.kw(),
    )  # fmt: skip
    return {"labels": reference.like(carried)}


class FuseOptions(AnalysisOptions):
    radius: int = Field(default=2, ge=1)


def _check_pair(o: FuseOptions, ports: Set[str]) -> None:
    if ("images" in ports) != ("target" in ports):
        raise ValueError("weighted votes need both images and target")


def _check_fuse(o: FuseOptions, given: Any, counts: dict[str, int]) -> None:
    if counts.get("images", counts["labels"]) != counts["labels"]:
        raise ValueError(f"one image per label map, got {counts}")


@register_analysis(
    "fuse_labels",
    options=FuseOptions,
    reads={"labels*": "labels", "images*?": "volume", "target?": "volume"},
    writes={"labels": "labels"},
    uses=("spatial.fuse_labels",),
    rule=_check_pair,
    check=_check_fuse,
)
def fuse_labels(
    o: FuseOptions, labels: list[Any], images: Any = None, target: Any = None
) -> dict[str, Any]:
    """One label map from several atlases on one grid, by votes or votes weighed by likeness."""
    pictures = None if images is None else [i.data for i in images]
    fused = library("spatial").fuse_labels(
        [i.data for i in labels], images=pictures, target=data(target), **o.kw()
    )
    return {"labels": labels[0].like(fused)}


@register_analysis(
    "region_statistics",
    reads={"labels": "labels", "image?": "volume"},
    writes={"regions": "table"},
    uses=("spatial.region_statistics",),
)
def region_statistics(o: AnalysisOptions, labels: Any, image: Any = None) -> dict[str, Any]:
    """The volume of every label, and the mean and median of the image in it."""
    found = library("spatial").region_statistics(labels.data, labels.grid, data(image))
    names = ("volume_mm3", *(() if image is None else ("mean", "median")))
    columns = {n: tuple(float(row[n]) for row in found.values()) for n in names}
    return {"regions": Table({"label": tuple(found), **columns})}
