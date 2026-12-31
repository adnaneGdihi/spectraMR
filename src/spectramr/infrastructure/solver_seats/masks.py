"""The masks an arm's loader draws, against what a solver's row is built for."""

from __future__ import annotations

from typing import Any, NamedTuple

from spectramr.data.chain.registry import build_transform
from spectramr.data.rep_mask_patterns import CARTESIAN_1D, EQUISPACED, PARTIAL_FOURIER
from spectramr.data.stage_common import loader_mask

__all__ = ["SAMPLINGS", "DrawnMask", "drawn_masks", "mask_defects"]

_REPETITION_MASK = "complementary_rep_masking"
#: The patterns of both loader masks that draw whole lines; every other one draws points.
_LINES = (CARTESIAN_1D, EQUISPACED, PARTIAL_FOURIER, "random_cartesian", "variable_density_1d")


class SamplingNeed(NamedTuple):
    """The kind of mask a ``sampling`` value needs, and if it needs a sampled centre block or
    must have none. ``None``: either way."""

    kind: str | None
    calibration: bool | None


#: Every ``sampling`` value of a solver row these rules answer.
SAMPLINGS: dict[str, SamplingNeed] = {
    "any": SamplingNeed(None, None),
    "incoherent": SamplingNeed("irregular", None),
    "lattice": SamplingNeed("regular", None),
    # Every R-th line and no others: the unfolding is one small solve per set of aliased pixels.
    "uniform": SamplingNeed("regular", False),
    "lattice_with_calibration": SamplingNeed("regular", True),
    "with_calibration": SamplingNeed(None, True),
    "partial_fourier": SamplingNeed("one-sided", None),
}
_WANTED = {
    "regular": "a regular line lattice",
    "irregular": "incoherent sampling",
    "one-sided": "a one-sided block of lines (pattern {name: partial_fourier, fraction, side})",
}


class DrawnMask(NamedTuple):
    """One mask the arm's loader draws: its block's key, what it declares and under which names."""

    key: str
    pattern: str
    acceleration: float
    center_fraction: float
    pattern_field: str
    acceleration_field: str

    #: The sampled share of the acquired lines, of a one-sided block.
    fraction: float | None = None

    @property
    def kind(self) -> str:
        return {EQUISPACED: "regular", PARTIAL_FOURIER: "one-sided"}.get(self.pattern, "irregular")


def drawn_masks(settings: Any, loader_draws: bool) -> tuple[list[DrawnMask], list[tuple[str, str]]]:
    """The masks drawn, and the refusals of a transform that could not be built."""
    out, refused = [], []
    if loader_draws:
        block = settings.undersampling
        out.append(
            DrawnMask(
                "undersampling",
                loader_mask._resolve_loader_pattern(block.sampling_pattern),
                float(block.base_acceleration),
                float(block.center_fraction),
                "sampling_pattern",
                "base_acceleration",
            )
        )
    key = f"data.processing.transforms[{_REPETITION_MASK}]"
    for entry in settings.data.processing.transforms or []:
        if entry.name != _REPETITION_MASK:
            continue
        try:
            drawn = build_transform(entry.name, **(getattr(entry, "kwargs", None) or {}))
        except (TypeError, ValueError) as exc:
            refused.append((key, str(exc)))
            continue
        block = drawn.pattern if isinstance(drawn.pattern, dict) else {"name": drawn.pattern}
        out.append(
            DrawnMask(
                key,
                block["name"],
                drawn.acceleration,
                drawn.center_fraction,
                "pattern",
                "acceleration",
                block.get("fraction"),
            )
        )
    return out, refused


def mask_defects(
    masks: list[DrawnMask], meta: dict[str, Any], coils: int | None
) -> list[tuple[str, str]]:
    """The drawn lines, centre block and R against what the solver row is built for. With ``coils``
    unknown the solve itself holds R to them."""
    name, need = meta["name"], SAMPLINGS[meta["sampling"]]
    out: list[tuple[str, str]] = []
    if need.kind:
        out += [
            (
                f"{m.key}.{m.pattern_field}",
                f"{name} needs {_WANTED[need.kind]} and the loader's {m.pattern!r} samples are "
                f"{m.kind}.",
            )
            for m in masks
            if m.kind != need.kind
        ]
    if need.calibration is False:
        out += [
            (
                f"{m.key}.center_fraction",
                f"{name} takes every R-th line and no others: {m.key}.center_fraction is "
                f"{m.center_fraction:g}, which adds a centre block; set 0.",
            )
            for m in masks
            if m.center_fraction > 0
        ]
    elif need.calibration:
        out += [
            (
                f"{m.key}.center_fraction",
                f"{name} fits its kernel on the centre block: {m.key}.center_fraction is "
                f"{m.center_fraction:g}, which leaves none.",
            )
            for m in masks
            if m.center_fraction <= 0
        ]
    # The row's ``reduction_over_coils`` limit, where the solve would raise on it.
    limits = [q[2] for q in meta["quality"] if q[0] == "reduction_over_coils" and q[3] == "raise"]
    out += [
        (
            f"{m.key}.{m.acceleration_field}",
            f"{name} cannot take R = {m.acceleration:g} on {coils} coils: R over the coils must "
            f"be at most {limit:g}.",
        )
        for limit in limits
        for m in masks
        # The solver measures it on every line mask and on no 2-D one.
        if coils and m.pattern in _LINES and m.acceleration / coils > limit
    ]
    return out
