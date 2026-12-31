"""The first-level and group models of functional MRI, and the sign-flip test."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal

import numpy as np
import torch
from pydantic import AfterValidator, Field

from spectramr.config.schemas.analysis import NAME
from spectramr.data.analysis import Table
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._library import library
from spectramr.infrastructure.analysis.steps.fmri import check_confounds


def _not_all_zero(weights: dict[str, float]) -> dict[str, float]:
    if not any(weights.values()):
        raise ValueError("a contrast needs a weight that is not zero")
    return weights


def _independent(rows: tuple[dict[str, float], ...]) -> tuple[dict[str, float], ...]:
    names = list(dict.fromkeys(name for row in rows for name in row))
    if np.linalg.matrix_rank([[row.get(n, 0.0) for n in names] for row in rows]) < len(rows):
        raise ValueError("the rows of an F contrast must be independent")
    return rows


Weights = Annotated[dict[str, float], AfterValidator(_not_all_zero)]
Rows = Annotated[tuple[Weights, ...], Field(min_length=1), AfterValidator(_independent)]
#: A contrast names files.
Name = Annotated[str, Field(pattern=NAME)]
_T_MAPS = ("effect", "variance", "t", "z", "p")
_F_MAPS = ("f", "z", "p")


class ContrastOptions(AnalysisOptions):
    """``contrasts`` are t tests, ``f_contrasts`` several rows tested together; each by name, with
    the weight of every design column it uses."""

    contrasts: dict[Name, Weights] = Field(default_factory=dict)
    f_contrasts: dict[Name, Rows] = Field(default_factory=dict)
    threshold: Literal["fdr", "bonferroni"] | None = None
    #: The false discovery rate, or the family-wise error.
    level: float = Field(default=0.05, gt=0, lt=1)

    def rows(self) -> list[Weights]:
        return [*self.contrasts.values(), *(r for rows in self.f_contrasts.values() for r in rows)]


def _contrast_outputs(o: ContrastOptions) -> dict[str, str]:
    """``<contrast>_<map>`` for every map, and the table and report of the model."""
    kept = ("significant",) if o.threshold else ()
    named = [(o.contrasts, _T_MAPS), (o.f_contrasts, _F_MAPS)]
    if both := sorted(set(o.contrasts) & set(o.f_contrasts)):
        raise ValueError(f"contrasts and f_contrasts share the names {both}")
    if not (o.contrasts or o.f_contrasts):
        raise ValueError("name at least one contrast")
    maps = {f"{n}_{m}": "volume" for group, all_maps in named for n in group for m in all_maps}
    masks = {f"{n}_{m}": "mask" for group, _ in named for n in group for m in kept}
    return {**maps, **masks, "design": "table", "report": "json"}


class _Voxels:
    """The voxels a model is fitted on, those of ``mask`` or all of ``image``, and the way back."""

    def __init__(self, image: Any, mask: Any) -> None:
        self._image = image
        self._at = None if mask is None else mask.data.flatten().nonzero()[:, 0]
        if self._at is not None and not len(self._at):
            raise ValueError("the mask is empty")

    def take(self, x: torch.Tensor) -> torch.Tensor:
        """``x (X, Y, Z, ...)`` as ``(voxels, ...)``, or as it is without a mask."""
        return x if self._at is None else x.flatten(0, 2).index_select(0, self._at)

    def stack(self, images: list[Any]) -> torch.Tensor:
        return torch.stack([self.take(i.data) for i in images], dim=-1)

    def image(self, values: torch.Tensor, outside: float) -> Any:
        if self._at is not None:
            space = self._image.shape[:3]
            full = values.new_full((math.prod(space),), outside)
            values = full.index_copy_(0, self._at, values).reshape(space)
        return self._image.like(values)


def _contrast_maps(o: ContrastOptions, fit: Any, voxels: _Voxels) -> tuple[dict, dict]:
    """The maps of every contrast as images, and what the report says of each."""
    rules = {
        "fdr": library("fmri").fdr_threshold,
        "bonferroni": library("fmri").bonferroni_threshold,
    }
    tests: list[tuple[str, Any, tuple[str, ...]]]
    tests = [(n, fit.contrast(w), _T_MAPS) for n, w in o.contrasts.items()]
    tests += [(n, fit.f_contrast(list(rows)), _F_MAPS) for n, rows in o.f_contrasts.items()]
    maps, report = {}, {}
    for name, result, kept in tests:
        maps |= {f"{name}_{m}": voxels.image(getattr(result, m), m == "p") for m in kept}
        report[name] = {"degrees_of_freedom": result.dof}
        if o.threshold:
            found = rules[o.threshold](result.p, o.level)
            maps[f"{name}_significant"] = voxels.image(found.significant, False)
            report[name] |= {
                "rule": o.threshold, "level": o.level, "p_threshold": found.p_threshold,
                "significant_voxels": int(found.significant.sum()),
            }  # fmt: skip
    return maps, report


def _refuse_columns(o: ContrastOptions, known: set[str]) -> None:
    if unknown := sorted({c for row in o.rows() for c in row} - known):
        raise ValueError(f"contrasts use {unknown}, which the design lacks; it has {sorted(known)}")


class HrfOptions(AnalysisOptions):
    """The haemodynamic response: a gamma function and its undershoot, seconds."""

    response_delay_s: float = Field(default=6.0, gt=0)
    undershoot_delay_s: float = Field(default=16.0, gt=0)
    response_dispersion_s: float = Field(default=1.0, gt=0)
    undershoot_dispersion_s: float = Field(default=1.0, gt=0)
    undershoot_ratio: float = Field(default=1.0 / 6.0, ge=0, lt=1)
    length_s: float = Field(default=32.0, gt=0)


class FirstLevelOptions(ContrastOptions):
    hrf: HrfOptions = Field(default_factory=HrfOptions)
    #: The time within a volume that its data stand for; None takes that of slice_timing, or half
    #: the repetition time.
    reference_s: float | None = Field(default=None, ge=0)
    high_pass_s: float | None = Field(default=128.0, gt=0)
    noise: Literal["ar1", "ols"] = "ar1"


def _conditions(events: Table) -> dict[str, Any]:
    """BIDS events by ``trial_type``; ``modulation`` weighs them where the file has it."""
    kinds = np.asarray(events.text("trial_type"))
    onset, duration = events.numbers("onset"), events.numbers("duration")
    weight = events.numbers("modulation") if "modulation" in events.columns else None
    out = {}
    for name in dict.fromkeys(kinds.tolist()):
        at = kinds == name
        scale = 1.0 if weight is None else tuple(weight[at])
        out[name] = library("functional_paradigm").Events(
            tuple(onset[at]), tuple(duration[at]), scale
        )
    return out


def _check_first_level(o: FirstLevelOptions, given: Mapping[str, Any], counts: Any) -> None:
    check_confounds(o, given, counts)
    if "events" not in given or ("confounds" in counts and "confounds" not in given):
        return  # a table that an earlier step makes
    extra = given["confounds"].columns if "confounds" in given else ()
    drifts = {c for row in o.rows() for c in row if c.startswith("drift")}
    _refuse_columns(o, {*_conditions(given["events"]), *extra, "constant", *drifts})


@register_analysis(
    "first_level",
    options=FirstLevelOptions,
    reads={"series": "series", "events": "table", "confounds?": "table", "mask?": "mask"},
    writes=_contrast_outputs,
    uses=(
        "fmri.bonferroni_threshold",
        "fmri.design_matrix",
        "fmri.fdr_threshold",
        "fmri.fit_glm",
        "functional_paradigm.Events",
        "functional_paradigm.HRF",
    ),
    needs_tr="series",
    check=_check_first_level,
)
def first_level(
    o: FirstLevelOptions, series: Any, events: Table, confounds: Any = None, mask: Any = None
) -> dict[str, Any]:
    """A general linear model per voxel, from a BIDS events table, and its named contrasts."""
    carried = series.reference_s
    if None not in (o.reference_s, carried) and o.reference_s != carried:
        raise ValueError(f"reference_s {o.reference_s} differs from slice_timing's {carried}")
    given = next(t for t in (o.reference_s, carried, series.tr_s / 2) if t is not None)
    named = {} if confounds is None else {
        "confounds": confounds.matrix(), "confound_names": tuple(confounds.columns)
    }  # fmt: skip
    shape = library("functional_paradigm").HRF(**o.hrf.kw())
    design = library("fmri").design_matrix(
        _conditions(events), np.arange(series.shape[-1]) * series.tr_s + given,
        high_pass_s=o.high_pass_s, hrf=shape, **named,
    )  # fmt: skip
    voxels = _Voxels(series, mask)
    fit = library("fmri").fit_glm(voxels.take(series.data), design, noise=o.noise)
    maps, tests = _contrast_maps(o, fit, voxels)
    report = {"tr_s": series.tr_s, "reference_s": given, "noise": o.noise, "contrasts": tests}
    return {**maps, "design": Table.of(design.names, design.matrix), "report": report}


class GroupOptions(ContrastOptions):
    contrasts: dict[Name, Weights] = Field(default_factory=lambda: {"mean": {"mean": 1.0}})


def _check_group(o: GroupOptions, given: Mapping[str, Any], counts: Mapping[str, int]) -> None:
    rows = len(given["design"]) if "design" in given else counts["effects"]
    if len({counts["effects"], counts.get("variances", counts["effects"]), rows}) != 1:
        raise ValueError(f"one effect, variance and design row per subject; got {counts}, {rows=}")
    if "design" in given:
        matrix = given["design"].matrix()
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < matrix.shape[1]:
            raise ValueError("the columns of the design must be finite and independent")
        if len(matrix) <= matrix.shape[1]:
            raise ValueError(f"{len(matrix)} subjects cannot fit {matrix.shape[1]} columns")
    elif counts["effects"] < 2:
        raise ValueError("a group needs two or more subjects")
    if "design" in given or "design" not in counts:
        _refuse_columns(o, set(given["design"].columns) if "design" in given else {"mean"})


@register_analysis(
    "group",
    options=GroupOptions,
    reads={"effects*": "volume", "variances*?": "volume", "design?": "table", "mask?": "mask"},
    writes=_contrast_outputs,
    uses=("fmri.Design", "fmri.bonferroni_threshold", "fmri.fdr_threshold", "fmri.fit_group"),
    check=_check_group,
)
def group(
    o: GroupOptions, effects: list[Any], variances: Any = None, design: Any = None, mask: Any = None
) -> dict[str, Any]:
    """The group model over one effect map per subject, weighed by their variances when given."""
    model = None
    if design is not None:
        model = library("fmri").Design(design.matrix(), tuple(design.columns))
    voxels = _Voxels(effects[0], mask)
    within = None if variances is None else voxels.stack(variances)
    fit = library("fmri").fit_group(voxels.stack(effects), within, design=model)
    maps, tests = _contrast_maps(o, fit, voxels)
    table = Table({"mean": (1.0,) * len(effects)}) if design is None else design
    return {**maps, "design": table, "report": {"subjects": len(effects), "contrasts": tests}}


class SignFlipOptions(AnalysisOptions):
    #: Joins voxels with ``t`` beyond it into clusters and tests their size; None tests voxels alone.
    cluster_t: float | None = Field(default=None, gt=0)
    permutations: int = Field(default=5000, ge=1)
    seed: int = Field(default=0, ge=0)


def _sign_flip_outputs(o: SignFlipOptions) -> dict[str, str]:
    maps = ("t", "p_voxel", *(("p_cluster",) if o.cluster_t is not None else ()))
    return {**dict.fromkeys(maps, "volume"), "report": "json"}


def _check_subjects(o: SignFlipOptions, given: Any, counts: Mapping[str, int]) -> None:
    if counts["effects"] < 2:
        raise ValueError("a sign-flip test needs two or more subjects")


def _box(mask: Any) -> tuple[slice, ...]:
    """The smallest block that holds the mask: clusters need neighbours, so no list of voxels."""
    at = mask.data.nonzero()
    if not len(at):
        raise ValueError("the mask is empty")
    ends = zip(at.amin(0).tolist(), at.amax(0).tolist(), strict=True)
    return tuple(slice(low, high + 1) for low, high in ends)


@register_analysis(
    "sign_flip",
    options=SignFlipOptions,
    reads={"effects*": "volume", "mask?": "mask"},
    writes=_sign_flip_outputs,
    uses=("fmri.sign_flip_test",),
    check=_check_subjects,
)
def sign_flip(o: SignFlipOptions, effects: list[Any], mask: Any = None) -> dict[str, Any]:
    """A permutation test of the mean effect: family-wise p per voxel, and per cluster."""
    box = (slice(None),) * 3 if mask is None else _box(mask)
    inside = None if mask is None else mask.data[box]
    test = library("fmri").sign_flip_test(
        torch.stack([e.data[box] for e in effects], dim=-1), mask=inside, **o.kw()
    )
    maps = {}
    for name, outside in (("t", 0.0), ("p_voxel", 1.0), ("p_cluster", 1.0)):
        if (found := getattr(test, name)) is not None:
            full = found.new_full(effects[0].shape, outside)
            full[box] = found
            maps[name] = effects[0].like(full)
    return {**maps, "report": {"subjects": len(effects), "sign_choices": test.choices}}
