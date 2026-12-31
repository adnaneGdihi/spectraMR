"""MR elastography: from wave images to the complex shear modulus.

``dimensions: 2`` treats every slice on its own, for stacks whose slices are too few or too thick
for derivatives across them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field, field_validator

from spectramr.data.analysis import Image
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import library


class PlaneOptions(AnalysisOptions):
    dimensions: Literal[2, 3] = 3


def _by_space(run: Callable[..., Any], dimensions: int, *given: Any) -> Any:
    """``run`` on tensors ``(..., X, Y, Z)``, or on ``(..., X, Y)`` of each slice, stacked again."""
    if dimensions == 3:
        return run(*given)
    slices = zip(*(x.unbind(-1) for x in given), strict=True)
    return torch.stack([run(*(x.contiguous() for x in one)) for one in slices], dim=-1)


def _components(image: Image) -> Any:
    """A wave as ``(C, X, Y, Z)``, with one component where the file has none."""
    return image.data[None] if image.data.ndim == 3 else image.first


def _wave(like: Image, components: Any, single: bool) -> Image:
    return like.last(components[0] if single else components)


class WaveOptions(PlaneOptions):
    unwrap: bool = True


def _check_offsets(o: WaveOptions, given: Mapping[str, Any], counts: Any) -> None:
    if "phase" in given and given["phase"].shape[3] < 3:
        raise ValueError(f"a harmonic needs 3 or more offsets, got {given['phase'].shape[3]}")


@register_analysis(
    "wave_harmonic",
    options=WaveOptions,
    reads={"phase": "wave_images", "mask?": "mask"},
    writes={"wave": "wave"},
    uses=("elastography.wave_harmonic",),
    check=_check_offsets,
)
def wave_harmonic(o: WaveOptions, phase: Any, mask: Any = None) -> dict[str, Any]:
    """The complex first harmonic of wave images over the offsets of one period."""
    single = phase.data.ndim == 4
    offsets = (phase.data[..., None] if single else phase.data).permute(4, 3, 0, 1, 2).contiguous()
    inside = () if mask is None else (mask.data,)

    def one(waves: Any, keep: Any = None) -> Any:
        return library("elastography").wave_harmonic(waves, mask=keep, unwrap=o.unwrap)

    wave = torch.stack([_by_space(one, o.dimensions, x, *inside) for x in offsets])
    return {"wave": _wave(phase, wave, single)}


class HighpassOptions(PlaneOptions):
    #: Cycles per mm.
    cutoff: float = Field(gt=0)
    order: int = Field(default=4, ge=1)


@register_analysis(
    "highpass",
    options=HighpassOptions,
    reads={"wave": "wave"},
    writes={"wave": "wave"},
    uses=("elastography.highpass",),
)
def highpass(o: HighpassOptions, wave: Any) -> dict[str, Any]:
    """Take compression waves and drift out of a wave by a radial Butterworth filter."""
    field = _components(wave)
    slices = o.dimensions == 2  # the filter takes the last axes: the slices go in front
    out = library("elastography").highpass(
        field.movedim(-1, 0) if slices else field, wave.voxel_mm[: o.dimensions], o.cutoff,
        order=o.order,
    )  # fmt: skip
    out = out.movedim(0, -1) if slices else out
    return {"wave": _wave(wave, out, wave.data.ndim == 3)}


def _three_components(shape: tuple[int, ...]) -> None:
    if len(shape) != 4 or shape[-1] != 3:
        raise ValueError(f"the curl needs the three components of the wave, got {shape}")


def _check_curl(o: AnalysisOptions, given: Mapping[str, Any], counts: Any) -> None:
    if "wave" in given:
        _three_components(given["wave"].shape)


@register_analysis(
    "curl",
    reads={"wave": "wave"},
    writes={"wave": "wave"},
    uses=("elastography.curl",),
    check=_check_curl,
)
def curl(o: AnalysisOptions, wave: Any) -> dict[str, Any]:
    """The curl of a wave of three components along the voxel axes, on the voxels inside its
    border."""
    _three_components(wave.shape)
    turned = library("elastography").curl(wave.first, wave.voxel_mm)
    edge = (np.array(wave.shape[:3]) - turned.shape[1:]) // 2
    affine = wave.affine.copy()
    affine[:3, 3] += affine[:3, :3] @ edge
    return {"wave": wave.last(turned, affine=affine)}


_MAPS = ("storage", "loss", "magnitude", "angle", "speed", "residual")


class InvertOptions(PlaneOptions):
    frequency: float = Field(gt=0)
    density: float = Field(default=1000.0, gt=0)
    smooth: float = Field(default=1.0, ge=0)
    average: int = Field(default=5, ge=1)

    @field_validator("average")
    @classmethod
    def _odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("must be odd")
        return value


@register_analysis(
    "invert",
    options=InvertOptions,
    reads={"wave": "wave"},
    writes=dict.fromkeys(_MAPS, "volume"),
    uses=("elastography.invert",),
)
def invert(o: InvertOptions, wave: Any) -> dict[str, Any]:
    """The complex shear modulus (Pa) and the wave speed (m/s), NaN at the borders."""
    voxel = wave.voxel_mm[: o.dimensions]

    def one(displacement: Any) -> Any:
        maps = library("elastography").invert(displacement, voxel, **o.kw("dimensions"))
        return torch.stack([maps[n] for n in _MAPS])

    out = _by_space(one, o.dimensions, _components(wave))
    return {n: wave.like(m) for n, m in zip(_MAPS, out, strict=True)}
