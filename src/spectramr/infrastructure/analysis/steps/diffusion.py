"""Diffusion: correction of the series, kurtosis, NODDI and fibre orientation distributions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from spectramr.data.analysis import Gradients
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._levels import Registering
from spectramr.infrastructure.analysis.steps._library import data, library

_SERIES = {"series": "series", "gradients": "gradients"}


def _table(series: Any, gradients: Gradients) -> tuple[Any, Any, Any]:
    """The series with its volumes in front, the b-values and the LPS directions."""
    return series.front, gradients.bvals, gradients.lps(series.grid)


def _images(series: Any, maps: dict[str, Any]) -> dict[str, Any]:
    """Maps of the library as images; those with components have them in front."""
    return {name: series.last(found) for name, found in maps.items()}


def _check_table(o: Any, given: Mapping[str, Any], counts: Any) -> None:
    if {"series", "gradients"} <= set(given):
        volumes, table = given["series"].shape[-1], len(given["gradients"].bvals)
        if volumes != table:
            raise ValueError(f"{table} b-values and directions for {volumes} volumes")


class CorrectDiffusionOptions(Registering):
    reference: int | None = Field(default=None, ge=0)
    kind: Literal["affine", "rigid"] = "affine"
    interpolation: Literal["linear", "nearest", "bspline"] = "linear"


_UNWEIGHTED = 50.0  # s/mm^2, the library's


def _check_correct(o: CorrectDiffusionOptions, given: Mapping[str, Any], counts: Any) -> None:
    _check_table(o, given, counts)
    if "gradients" not in given:
        return
    bvals = given["gradients"].bvals
    if o.reference is None and bvals.min() > _UNWEIGHTED:
        raise ValueError(f"no volume has b <= {_UNWEIGHTED:g}; name the reference volume")
    if o.reference is not None and o.reference >= len(bvals):
        raise ValueError(f"reference {o.reference}: there are {len(bvals)} volumes")


@register_analysis(
    "correct_diffusion",
    options=CorrectDiffusionOptions,
    reads=_SERIES,
    writes={"series": "same:series", "gradients": "gradients"},
    uses=("cleanup.correct_diffusion", "spatial.Level"),
    check=_check_correct,
)
def correct_diffusion(
    o: CorrectDiffusionOptions, series: Any, gradients: Gradients
) -> dict[str, Any]:
    """Head motion and the linear part of eddy distortion; the directions are turned with the head."""
    _, bvals, bvecs = _table(series, gradients)
    done = library("cleanup").correct_diffusion(series.first, series.grid, bvals, bvecs, **o.kw())
    return {
        "series": series.last(done.series),
        "gradients": gradients.turned(done.bvecs, series.grid),
    }


class KurtosisOptions(AnalysisOptions):
    reweight: int = Field(default=2, ge=0)
    floor: float = Field(default=1e-4, ge=0)


@register_analysis(
    "kurtosis",
    options=KurtosisOptions,
    reads=_SERIES,
    writes={
        **dict.fromkeys(("md", "ad", "rd", "fa", "mk", "ak", "rk", "s0"), "volume"),
        **dict.fromkeys(("direction", "tensor", "kurtosis_tensor"), "components"),
        "valid": "mask",
    },
    uses=("diffusion.kurtosis",),
    check=_check_table,
)
def kurtosis(o: KurtosisOptions, series: Any, gradients: Gradients) -> dict[str, Any]:
    """Diffusion and kurtosis tensors and their maps, NaN where the fit is not valid."""
    return _images(series, library("diffusion").kurtosis(*_table(series, gradients), **o.kw()))


@register_analysis(
    "noddi",
    reads=_SERIES,
    writes={
        **dict.fromkeys(("vic", "odi", "kappa", "viso", "s0", "residual"), "volume"),
        "direction": "components",
        "valid": "mask",
    },
    uses=("diffusion.noddi",),
    check=_check_table,
)
def noddi(o: AnalysisOptions, series: Any, gradients: Gradients) -> dict[str, Any]:
    """Neurite density, orientation dispersion and free water."""
    return _images(series, library("diffusion").noddi(*_table(series, gradients)))


class ResponseOptions(AnalysisOptions):
    lmax: int = Field(default=8, ge=2, multiple_of=2)
    voxel_count: int = Field(default=300, ge=1)


@register_analysis(
    "response",
    options=ResponseOptions,
    reads={**_SERIES, "mask?": "mask"},
    writes={"response": "response"},
    uses=("diffusion.fibre_response",),
    check=_check_table,
)
def response(
    o: ResponseOptions, series: Any, gradients: Gradients, mask: Any = None
) -> dict[str, Any]:
    """The signal of one fibre population, from the voxels of the mask or the most anisotropic."""
    fitted = library("diffusion").fibre_response(
        *_table(series, gradients), mask=data(mask), **o.kw()
    )
    return {"response": fitted}


class CsdOptions(AnalysisOptions):
    lmax: int = Field(default=8, ge=2, multiple_of=2)
    penalty: float = Field(default=1.0, gt=0)
    threshold: float = Field(default=0.1, ge=0, lt=1)
    iterations: int = Field(default=50, ge=1)


def _check_csd(o: CsdOptions, given: Mapping[str, Any], counts: Any) -> None:
    _check_table(o, given, counts)
    if "response" in given and len(given["response"]) != o.lmax // 2 + 1:
        raise ValueError(
            f"lmax {o.lmax} needs a response of {o.lmax // 2 + 1} coefficients, "
            f"it has {len(given['response'])}"
        )


@register_analysis(
    "csd",
    options=CsdOptions,
    reads={**_SERIES, "response": "response"},
    writes={"fod": "harmonics"},
    uses=("diffusion.csd",),
    check=_check_csd,
)
def csd(o: CsdOptions, series: Any, gradients: Gradients, response: Any) -> dict[str, Any]:
    """The fibre orientation distribution of a single-shell series, harmonics in LPS axes."""
    fod = library("diffusion").csd(*_table(series, gradients), response, **o.kw())
    return _images(series, {"fod": fod})
